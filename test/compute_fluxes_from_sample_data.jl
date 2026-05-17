#=
Compute radiative fluxes from GEOS-Chem sample data using RRTMGP.jl.

Input files (in sample_data/):
  - aerosol_mass.nc: aerosol mass concentrations (µg/m³)
  - met.nc: temperature, pressure, dz, humidity, surface fields
  - species_conc.nc: gas concentrations (not used directly; H₂O from met.nc)

Assumptions:
  - Sea salt and dust in one size bin (2 µm effective radius)
  - Clear sky (no clouds)
  - O₃ from RRTMGP climatological profile
  - Global mean values for CO₂, CH₄, N₂O, N₂, O₂, CO
=#

using Pkg.Artifacts
using NCDatasets
import ClimaComms
@static pkgversion(ClimaComms) >= v"0.6" && ClimaComms.@import_required_backends

using RRTMGP
using RRTMGP: RRTMGPGridParams
using RRTMGP.Vmrs
using RRTMGP.LookUpTables
using RRTMGP.AtmosphericStates
using RRTMGP.Optics
using RRTMGP.Sources
using RRTMGP.BCs
using RRTMGP.Fluxes
using RRTMGP.AngularDiscretizations
using RRTMGP.RTE
using RRTMGP.RTESolver
import RRTMGP.Parameters.RRTMGPParameters
import ClimaParams as CP
using RRTMGP.ArtifactPaths

# ──────────────────────────────────────────────────────────────────────────────
# Helper: interpolate O₃ climatology from RRTMGP reference to target pressures
# ──────────────────────────────────────────────────────────────────────────────
"""
    interp_o3_climatology(p_lay_target, FT)

Load O₃ VMR from RRTMGP all-sky input file (col 1) and interpolate in
log-pressure to the target layer pressures `p_lay_target` (Pa).
Returns an array of the same size as `p_lay_target`.
"""
function interp_o3_climatology(p_lay_target::AbstractVector, ::Type{FT}) where {FT}
    input_file = get_input_filename(:gas_clouds_aerosols, :lw)
    ds_ref = Dataset(input_file, "r")
    o3_ref = FT.(Array(ds_ref["o3"])[1, :])   # (nlay_ref,)
    p_ref  = FT.(Array(ds_ref["p_lay"])[1, :]) # Pa, surface-first
    close(ds_ref)

    # Reverse to get ascending log-pressure (TOA → surface)
    ln_p_ref = log.(reverse(p_ref))
    o3_rev   = reverse(o3_ref)
    n_ref    = length(ln_p_ref)

    o3_out = similar(p_lay_target)
    for i in eachindex(p_lay_target)
        lnp = log(p_lay_target[i])
        # Clamp to reference range
        if lnp <= ln_p_ref[1]
            o3_out[i] = o3_rev[1]
        elseif lnp >= ln_p_ref[end]
            o3_out[i] = o3_rev[end]
        else
            # Find bracketing interval
            idx = searchsortedlast(ln_p_ref, lnp)
            idx = clamp(idx, 1, n_ref - 1)
            frac = (lnp - ln_p_ref[idx]) / (ln_p_ref[idx + 1] - ln_p_ref[idx])
            o3_out[i] = o3_rev[idx] * (FT(1) - frac) + o3_rev[idx + 1] * frac
        end
        o3_out[i] = max(FT(0), o3_out[i])
    end
    return o3_out
end

# ──────────────────────────────────────────────────────────────────────────────
# Main function
# ──────────────────────────────────────────────────────────────────────────────
function compute_sample_fluxes(::Type{FT} = Float64; input_dir = nothing, output_dir = nothing) where {FT <: AbstractFloat}
    overrides = (; grav = 9.80665, molmass_dryair = 0.028964, molmass_water = 0.018016)
    param_set = RRTMGPParameters(FT, overrides)

    context = ClimaComms.context()
    device  = ClimaComms.device(context)
    DA      = ClimaComms.array_type(device)

    sample_dir = isnothing(input_dir) ? joinpath(@__DIR__, "..", "sample_data") : input_dir

    # ── 1. Load lookup tables ────────────────────────────────────────────────
    lw_file      = get_lookup_filename(:gas, :lw)
    lw_cld_file  = get_lookup_filename(:cloud, :lw)
    lw_aero_file = get_lookup_filename(:aerosol, :lw)
    sw_file      = get_lookup_filename(:gas, :sw)
    sw_cld_file  = get_lookup_filename(:cloud, :sw)
    sw_aero_file = get_lookup_filename(:aerosol, :sw)

    lookup_lw, idx_gases = Dataset(lw_file, "r") do ds; LookUpLW(ds, FT, DA); end
    lookup_lw_cld = Dataset(lw_cld_file, "r") do ds; LookUpCld(ds, FT, DA); end
    lookup_lw_aero, idx_aerosol, idx_aerosize = Dataset(lw_aero_file, "r") do ds
        LookUpAerosolMerra(ds, FT, DA)
    end

    lookup_sw, _ = Dataset(sw_file, "r") do ds; LookUpSW(ds, FT, DA); end
    lookup_sw_cld = Dataset(sw_cld_file, "r") do ds; LookUpCld(ds, FT, DA); end
    lookup_sw_aero, _, _ = Dataset(sw_aero_file, "r") do ds
        LookUpAerosolMerra(ds, FT, DA)
    end

    ngas    = LookUpTables.get_n_gases(lookup_lw)
    nbnd_lw = LookUpTables.get_n_bnd(lookup_lw)
    nbnd_sw = LookUpTables.get_n_bnd(lookup_sw)
    n_aerosols = length(idx_aerosol)
    n_aerosize = maximum(values(idx_aerosize))

    # ── 2. Read meteorological data ──────────────────────────────────────────
    ds_met = Dataset(joinpath(sample_dir, "met.nc"), "r")
    nlon = Int(ds_met.dim["lon"])
    nlat = Int(ds_met.dim["lat"])
    nlay = Int(ds_met.dim["lev"])
    nlev = nlay + 1
    ntime = Int(ds_met.dim["time"])

    lon_vals = FT.(Array(ds_met["lon"]))
    lat_vals = FT.(Array(ds_met["lat"]))

    # Hybrid coefficients for interface pressures (hPa)
    hyai = FT.(replace(Array(ds_met["hyai"]), missing => FT(0)))  # (nlev,)
    hybi = FT.(replace(Array(ds_met["hybi"]), missing => FT(0)))  # (nlev,)
    P0   = FT(coalesce(ds_met["P0"][], FT(1000)))       # reference pressure (hPa)

    # Helper to read field, replacing missing
    readfield(ds, vn) = FT.(replace(Array(ds[vn]), missing => FT(0)))

    # 4-D fields: (lon, lat, lev, time)
    T_4d      = readfield(ds_met, "Met_T")
    PMID_4d   = readfield(ds_met, "Met_PMID")       # hPa
    BXHEIGHT  = readfield(ds_met, "Met_BXHEIGHT")    # m
    AVGW_4d   = readfield(ds_met, "Met_AVGW")        # vol/vol dry air

    # 3-D fields: (lon, lat, time)
    TS_3d     = readfield(ds_met, "Met_TS")           # K
    SUNCOS_3d = readfield(ds_met, "Met_SUNCOS")       # cos SZA
    ALBD_3d   = readfield(ds_met, "Met_ALBD")         # surface albedo
    SLP_3d    = readfield(ds_met, "Met_SLP")           # sea level pressure hPa
    close(ds_met)

    # ── 3. Read aerosol mass data ────────────────────────────────────────────
    ds_aero = Dataset(joinpath(sample_dir, "aerosol_mass.nc"), "r")
    # Helper to read 4D field, replacing missing with 0
    read4d(ds, vn) = FT.(replace(Array(ds[vn]), missing => 0))
    # Dust bins 1-7, all in µg/m³
    dust_total = zeros(FT, nlon, nlat, nlay, ntime)
    for ibin in 1:7
        dust_total .+= read4d(ds_aero, "AerMassDUSTbin$ibin")
    end
    # Sea salt (accumulation + coarse)
    salt_total = read4d(ds_aero, "AerMassSALA") .+ read4d(ds_aero, "AerMassSALC")
    # Sulfate
    so4_mass = read4d(ds_aero, "AerMassSO4")
    # Black carbon
    bc_mass = read4d(ds_aero, "AerMassBC")
    # Organic carbon (POA + OPOA as proxy for hydrophobic OC)
    oc_mass = read4d(ds_aero, "AerMassPOA") .+ read4d(ds_aero, "AerMassOPOA")
    close(ds_aero)

    # ── 4. Compute O₃ climatology ────────────────────────────────────────────
    # Use a representative pressure column for interpolation
    p_ref_col = FT.(PMID_4d[1, 1, :, 1]) .* FT(100)  # hPa → Pa
    o3_profile = interp_o3_climatology(p_ref_col, FT)  # (nlay,)

    # ── 5. Allocate output arrays ────────────────────────────────────────────
    # Output: (lon, lat, nlev, time)
    flux_up_lw_out  = zeros(FT, nlon, nlat, nlev, ntime)
    flux_dn_lw_out  = zeros(FT, nlon, nlat, nlev, ntime)
    flux_net_lw_out = zeros(FT, nlon, nlat, nlev, ntime)
    flux_up_sw_out  = zeros(FT, nlon, nlat, nlev, ntime)
    flux_dn_sw_out  = zeros(FT, nlon, nlat, nlev, ntime)
    flux_net_sw_out = zeros(FT, nlon, nlat, nlev, ntime)

    # ── 6. Loop over time steps ──────────────────────────────────────────────
    for it in 1:ntime
        println("Processing time step $it / $ntime ...")
        ncol = nlon * nlat

        # -- Pressure at layer centers (Pa) --
        p_lay = zeros(FT, nlay, ncol)
        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            for ilay in 1:nlay
                p_lay[ilay, icol] = PMID_4d[ilon, ilat, ilay, it] * FT(100) # hPa→Pa
            end
        end

        # -- Pressure at level interfaces (Pa) from hybrid coefficients --
        # p_lev[k] = hyai[k] * 100 + hybi[k] * ps  (hyai in hPa, ps in Pa)
        p_lev = zeros(FT, nlev, ncol)
        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            ps = SLP_3d[ilon, ilat, it] * FT(100)  # surface pressure in Pa
            for ilev in 1:nlev
                p_lev[ilev, icol] = hyai[ilev] * FT(100) + hybi[ilev] * ps
            end
        end

        # -- Temperature at layer centers (K) --
        t_lay = zeros(FT, nlay, ncol)
        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            for ilay in 1:nlay
                t_lay[ilay, icol] = T_4d[ilon, ilat, ilay, it]
            end
        end

        # -- Temperature at level interfaces (interpolated) --
        t_lev = zeros(FT, nlev, ncol)
        for icol in 1:ncol
            # Linear interpolation in log-pressure
            for ilev in 2:nlay
                t_lev[ilev, icol] = (t_lay[ilev-1, icol] + t_lay[ilev, icol]) / FT(2)
            end
            t_lev[1, icol] = t_lay[1, icol] + (t_lay[1, icol] - t_lev[2, icol])
            t_lev[nlev, icol] = t_lay[nlay, icol] + (t_lay[nlay, icol] - t_lev[nlay, icol])
        end

        # -- Surface temperature --
        t_sfc = zeros(FT, ncol)
        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            t_sfc[icol] = TS_3d[ilon, ilat, it]
        end

        # -- Check orientation: bot_at_1 means p_lev[1] > p_lev[end] --
        bot_at_1 = p_lev[1, 1] > p_lev[end, 1]
        if !bot_at_1
            error("Expected surface at index 1 (bot_at_1=true), but p_lev[1]=$(p_lev[1,1]) < p_lev[end]=$(p_lev[end,1])")
        end

        # -- Gas VMRs --
        vmrat = zeros(FT, ngas, nlay, ncol)
        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            for ilay in 1:nlay
                vmrat[idx_gases["h2o"], ilay, icol] = max(FT(0), AVGW_4d[ilon, ilat, ilay, it])
            end
            vmrat[idx_gases["o3"], :, icol] .= o3_profile
        end
        # Global means (same as RRTMGP test)
        for icol in 1:ncol
            vmrat[idx_gases["co2"], :, icol] .= FT(348e-6)
            vmrat[idx_gases["ch4"], :, icol] .= FT(1650e-9)
            vmrat[idx_gases["n2o"], :, icol] .= FT(306e-9)
            vmrat[idx_gases["n2"], :, icol]  .= FT(0.7808)
            vmrat[idx_gases["o2"], :, icol]  .= FT(0.2095)
            vmrat[idx_gases["co"], :, icol]  .= FT(0)
        end
        vmr = Vmr(DA(vmrat))

        # -- Aerosol state --
        aero_mass_arr = zeros(FT, n_aerosols, nlay, ncol)
        aero_size_arr = zeros(FT, n_aerosize, nlay, ncol)
        aero_radius = FT(2.0)  # 2 µm effective radius

        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            for ilay in 1:nlay
                dz = BXHEIGHT[ilon, ilat, ilay, it]  # meters
                # Dust: sum all bins → dust1 (idx 1), convert µg/m³ → kg/m²
                dust_col = dust_total[ilon, ilat, ilay, it] * dz * FT(1e-9)
                aero_mass_arr[idx_aerosol["dust1"], ilay, icol] = dust_col
                if dust_col > 0
                    aero_size_arr[idx_aerosize[idx_aerosol["dust1"]], ilay, icol] = aero_radius
                end
                # Sea salt: sum → sea_salt1 (idx 2)
                salt_col = salt_total[ilon, ilat, ilay, it] * dz * FT(1e-9)
                aero_mass_arr[idx_aerosol["sea_salt1"], ilay, icol] = salt_col
                if salt_col > 0
                    aero_size_arr[idx_aerosize[idx_aerosol["sea_salt1"]], ilay, icol] = aero_radius
                end
                # Sulfate (idx 3)
                aero_mass_arr[idx_aerosol["sulfate"], ilay, icol] =
                    so4_mass[ilon, ilat, ilay, it] * dz * FT(1e-9)
                # Black carbon hydrophobic (idx 5)
                aero_mass_arr[idx_aerosol["black_carbon"], ilay, icol] =
                    bc_mass[ilon, ilat, ilay, it] * dz * FT(1e-9)
                # Organic carbon hydrophobic (idx 7)
                aero_mass_arr[idx_aerosol["organic_carbon"], ilay, icol] =
                    oc_mass[ilon, ilat, ilay, it] * dz * FT(1e-9)
            end
        end

        aerosol_state = AerosolState(
            DA{FT}(zeros(FT, ncol)),        # aod_sw_ext
            DA{FT}(zeros(FT, ncol)),        # aod_sw_sca
            DA{Bool}(undef, nlay, ncol),     # aero_mask (computed below)
            DA(aero_size_arr),
            DA(aero_mass_arr),
        )

        # -- Cloud state (clear sky) --
        cld_frac      = DA(zeros(FT, nlay, ncol))
        cld_mask_lw   = DA(zeros(Bool, nlay, ncol))
        cld_mask_sw   = DA(zeros(Bool, nlay, ncol))
        cld_r_eff_liq = DA(zeros(FT, nlay, ncol))
        cld_r_eff_ice = DA(zeros(FT, nlay, ncol))
        cld_path_liq  = DA(zeros(FT, nlay, ncol))
        cld_path_ice  = DA(zeros(FT, nlay, ncol))
        cloud_state = CloudState(
            cld_r_eff_liq, cld_r_eff_ice,
            cld_path_liq, cld_path_ice,
            cld_frac, cld_mask_lw, cld_mask_sw,
            MaxRandomOverlap(), 2,
        )

        # -- Compute column dry air and relative humidity --
        p_lay_da = DA(p_lay)
        p_lev_da = DA(p_lev)
        t_lay_da = DA(t_lay)
        t_lev_da = DA(t_lev)
        t_sfc_da = DA(t_sfc)

        col_dry = DA{FT, 2}(undef, nlay, ncol)
        rel_hum = DA{FT, 2}(undef, nlay, ncol)
        vmr_h2o = view(vmr.vmr, idx_gases["h2o"], :, :)
        lat = nothing
        lon = nothing

        compute_col_gas!(device, p_lev_da, col_dry, param_set, vmr_h2o, lat)
        compute_relative_humidity!(device, rel_hum, p_lay_da, t_lay_da, param_set, vmr_h2o)

        # -- Build layerdata and AtmosphericState --
        layerdata = similar(p_lay_da, 4, nlay, ncol)
        layerdata[1, :, :] .= col_dry
        layerdata[2, :, :] .= p_lay_da
        layerdata[3, :, :] .= t_lay_da
        layerdata[4, :, :] .= rel_hum

        as = AtmosphericState(lon, lat, layerdata, p_lev_da, t_lev_da, t_sfc_da,
                              vmr, cloud_state, aerosol_state)

        # -- Boundary conditions --
        sfc_emis = DA{FT, 2}(undef, nbnd_lw, ncol)
        sfc_emis .= FT(0.98)

        sfc_alb_direct  = DA{FT, 2}(undef, nbnd_sw, ncol)
        sfc_alb_diffuse = DA{FT, 2}(undef, nbnd_sw, ncol)
        cos_zenith_arr  = DA{FT, 1}(undef, ncol)
        irrad           = DA{FT, 1}(undef, ncol)

        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            alb = max(FT(0.06), ALBD_3d[ilon, ilat, it])
            sfc_alb_direct[:, icol]  .= alb
            sfc_alb_diffuse[:, icol] .= alb
            cos_zenith_arr[icol] = max(FT(0.01), SUNCOS_3d[ilon, ilat, it])
        end
        irrad .= FT(lookup_sw.solar_src_tot)

        # -- Set up solvers --
        grid_params = RRTMGPGridParams(FT; context, nlay, ncol)

        inc_flux = nothing
        slv_lw = TwoStreamLWRTE(grid_params; params = param_set, sfc_emis, inc_flux)

        inc_flux_diffuse = nothing
        slv_sw = TwoStreamSWRTE(grid_params;
            cos_zenith = cos_zenith_arr, toa_flux = irrad,
            sfc_alb_direct, inc_flux_diffuse, sfc_alb_diffuse)

        # -- Solve --
        metric_scaling = nothing
        solve_lw!(slv_lw, as, lookup_lw, lookup_lw_cld, lookup_lw_aero, metric_scaling)
        solve_sw!(slv_sw, as, lookup_sw, lookup_sw_cld, lookup_sw_aero, metric_scaling)

        # -- Extract fluxes and reshape to (lon, lat, nlev) --
        fu_lw  = Array(slv_lw.flux.flux_up)   # (nlev, ncol)
        fd_lw  = Array(slv_lw.flux.flux_dn)
        fn_lw  = Array(slv_lw.flux.flux_net)
        fu_sw  = Array(slv_sw.flux.flux_up)
        fd_sw  = Array(slv_sw.flux.flux_dn)
        fn_sw  = Array(slv_sw.flux.flux_net)

        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            flux_up_lw_out[ilon, ilat, :, it]  = fu_lw[:, icol]
            flux_dn_lw_out[ilon, ilat, :, it]  = fd_lw[:, icol]
            flux_net_lw_out[ilon, ilat, :, it] = fn_lw[:, icol]
            flux_up_sw_out[ilon, ilat, :, it]  = fu_sw[:, icol]
            flux_dn_sw_out[ilon, ilat, :, it]  = fd_sw[:, icol]
            flux_net_sw_out[ilon, ilat, :, it] = fn_sw[:, icol]
        end

        # -- Print summary --
        println("  LW flux_up  range: ", extrema(fu_lw))
        println("  LW flux_dn  range: ", extrema(fd_lw))
        println("  SW flux_up  range: ", extrema(fu_sw))
        println("  SW flux_dn  range: ", extrema(fd_sw))
        println("  Any NaN? LW_up=$(any(isnan, fu_lw)) SW_up=$(any(isnan, fu_sw))")
    end

    # ── 7. Save to NetCDF ────────────────────────────────────────────────────
    outfile = joinpath(isnothing(output_dir) ? sample_dir : output_dir, "radiative_fluxes.nc")
    println("\nSaving results to $outfile ...")

    ds_out = Dataset(outfile, "c")
    defDim(ds_out, "lon", nlon)
    defDim(ds_out, "lat", nlat)
    defDim(ds_out, "lev", nlev)
    defDim(ds_out, "time", ntime)

    v_lon = defVar(ds_out, "lon", FT, ("lon",))
    v_lat = defVar(ds_out, "lat", FT, ("lat",))
    v_lon[:] = lon_vals
    v_lat[:] = lat_vals

    for (name, data, desc) in [
        ("lw_flux_up",  flux_up_lw_out,  "Longwave upward flux"),
        ("lw_flux_dn",  flux_dn_lw_out,  "Longwave downward flux"),
        ("lw_flux_net", flux_net_lw_out, "Longwave net flux"),
        ("sw_flux_up",  flux_up_sw_out,  "Shortwave upward flux"),
        ("sw_flux_dn",  flux_dn_sw_out,  "Shortwave downward flux"),
        ("sw_flux_net", flux_net_sw_out, "Shortwave net flux"),
    ]
        v = defVar(ds_out, name, FT, ("lon", "lat", "lev", "time"))
        v.attrib["units"] = "W m-2"
        v.attrib["long_name"] = desc
        v[:, :, :, :] = data
    end

    close(ds_out)
    println("Done! Output written to $outfile")
    println("  Shape: (lon=$nlon, lat=$nlat, lev=$nlev, time=$ntime)")

    return outfile
end

# ── Run ──────────────────────────────────────────────────────────────────────
input_dir  = length(ARGS) >= 1 ? ARGS[1] : nothing
output_dir = length(ARGS) >= 2 ? ARGS[2] : input_dir
compute_sample_fluxes(Float64; input_dir, output_dir)
