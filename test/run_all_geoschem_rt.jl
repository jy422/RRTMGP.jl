#=
Batch runner: process all GEOSChem dates in a single Julia session
so that RRTMGP lookup tables and JIT compilation only happen once.

Usage:
  julia --project=<RT_zy_dir> run_all_geoschem_rt.jl [gc_dir] [aero5bins_dir] [output_dir]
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

const RT_BIN_RADII_UM = [
    sqrt(0.1 * 1.0),
    sqrt(1.0 * 1.8),
    sqrt(1.8 * 3.0),
    sqrt(3.0 * 6.0),
    sqrt(6.0 * 10.0),
]

# ── Load lookup tables once ───────────────────────────────────────────────────
function load_lookups(FT, DA)
    lw_file      = get_lookup_filename(:gas,     :lw)
    lw_cld_file  = get_lookup_filename(:cloud,   :lw)
    lw_aero_file = get_lookup_filename(:aerosol, :lw)
    sw_file      = get_lookup_filename(:gas,     :sw)
    sw_cld_file  = get_lookup_filename(:cloud,   :sw)
    sw_aero_file = get_lookup_filename(:aerosol, :sw)

    lookup_lw, idx_gases = Dataset(lw_file, "r") do ds; LookUpLW(ds, FT, DA); end
    lookup_lw_cld        = Dataset(lw_cld_file, "r") do ds; LookUpCld(ds, FT, DA); end
    lookup_lw_aero, idx_aerosol, idx_aerosize = Dataset(lw_aero_file, "r") do ds
        LookUpAerosolMerra(ds, FT, DA)
    end
    lookup_sw, _         = Dataset(sw_file, "r") do ds; LookUpSW(ds, FT, DA); end
    lookup_sw_cld        = Dataset(sw_cld_file, "r") do ds; LookUpCld(ds, FT, DA); end
    lookup_sw_aero, _, _ = Dataset(sw_aero_file, "r") do ds
        LookUpAerosolMerra(ds, FT, DA)
    end
    return (lookup_lw, lookup_lw_cld, lookup_lw_aero,
            lookup_sw, lookup_sw_cld, lookup_sw_aero,
            idx_gases, idx_aerosol, idx_aerosize)
end

# ── Process one date ──────────────────────────────────────────────────────────
function process_date(
    datestr, gc_dir, aero5bins_dir, output_dir,
    lookup_lw, lookup_lw_cld, lookup_lw_aero,
    lookup_sw, lookup_sw_cld, lookup_sw_aero,
    idx_gases, idx_aerosol, idx_aerosize,
    param_set, context, device, DA,
    FT::Type{<:AbstractFloat},
)
    met_file   = joinpath(gc_dir,        "GEOSChem.StateMet.$(datestr)_0000z.nc4")
    aero_file  = joinpath(gc_dir,        "GEOSChem.AerosolMass.$(datestr)_0000z.nc4")
    sp_file    = joinpath(gc_dir,        "GEOSChem.SpeciesConc.$(datestr)_0000z.nc4")
    aero5_file = joinpath(aero5bins_dir, "GEOSChem_RT_aerosol_5bins_lognormal_gaussian_$(datestr).nc")

    for f in (met_file, aero_file, sp_file, aero5_file)
        isfile(f) || (println("  SKIP: missing $f"); return nothing)
    end

    ngas       = LookUpTables.get_n_gases(lookup_lw)
    nbnd_lw    = LookUpTables.get_n_bnd(lookup_lw)
    nbnd_sw    = LookUpTables.get_n_bnd(lookup_sw)
    n_aerosols = length(idx_aerosol)
    n_aerosize = maximum(values(idx_aerosize))

    ds_met  = Dataset(met_file,   "r")
    ds_aero = Dataset(aero_file,  "r")
    ds_sp   = Dataset(sp_file,    "r")
    ds_a5   = Dataset(aero5_file, "r")

    nlon  = Int(ds_met.dim["lon"])
    nlat  = Int(ds_met.dim["lat"])
    nlay  = Int(ds_met.dim["lev"])
    nlev  = nlay + 1
    ntime = Int(ds_met.dim["time"])

    lon_vals = FT.(Array(ds_met["lon"]))
    lat_vals = FT.(Array(ds_met["lat"]))
    hyai     = FT.(replace(Array(ds_met["hyai"]), missing => FT(0)))
    hybi     = FT.(replace(Array(ds_met["hybi"]), missing => FT(0)))

    readfield(ds, vn) = FT.(replace(Array(ds[vn]), missing => FT(0)))

    T_4d     = readfield(ds_met, "Met_T")
    PMID_4d  = readfield(ds_met, "Met_PMID")
    BXHEIGHT = readfield(ds_met, "Met_BXHEIGHT")
    AVGW_4d  = readfield(ds_met, "Met_AVGW")
    TS_3d    = readfield(ds_met, "Met_TS")
    SUNCOS_3d = readfield(ds_met, "Met_SUNCOS")
    ALBD_3d  = readfield(ds_met, "Met_ALBD")
    SLP_3d   = readfield(ds_met, "Met_SLP")
    SO4_4d   = readfield(ds_aero, "AerMassSO4")
    O3_4d    = readfield(ds_sp,   "SpeciesConcVV_O3")
    dust     = [readfield(ds_a5, "Dust_conc_RTbin$i")    for i in 1:5]
    salt     = [readfield(ds_a5, "SeaSalt_conc_RTbin$i") for i in 1:5]
    BCPI     = readfield(ds_a5, "BCPI_conc")
    BCPO     = readfield(ds_a5, "BCPO_conc")
    OCPI     = readfield(ds_a5, "OCPI_conc")
    OCPO     = readfield(ds_a5, "OCPO_conc")

    close(ds_met); close(ds_aero); close(ds_sp); close(ds_a5)

    dust_aeroidx = [1, 8, 9, 10, 11]
    salt_aeroidx = [2, 12, 13, 14, 15]
    bin_radii    = FT.(RT_BIN_RADII_UM)

    flux_up_lw_out  = zeros(FT, nlon, nlat, nlev, ntime)
    flux_dn_lw_out  = zeros(FT, nlon, nlat, nlev, ntime)
    flux_net_lw_out = zeros(FT, nlon, nlat, nlev, ntime)
    flux_up_sw_out  = zeros(FT, nlon, nlat, nlev, ntime)
    flux_dn_sw_out  = zeros(FT, nlon, nlat, nlev, ntime)
    flux_net_sw_out = zeros(FT, nlon, nlat, nlev, ntime)

    for it in 1:ntime
        ncol = nlon * nlat

        p_lev = zeros(FT, nlev, ncol)
        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            ps   = SLP_3d[ilon, ilat, it] * FT(100)
            for ilev in 1:nlev
                p_lev[ilev, icol] = hyai[ilev] * FT(100) + hybi[ilev] * ps
            end
        end

        p_lay = zeros(FT, nlay, ncol)
        t_lay = zeros(FT, nlay, ncol)
        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            for ilay in 1:nlay
                p_lay[ilay, icol] = PMID_4d[ilon, ilat, ilay, it] * FT(100)
                t_lay[ilay, icol] = T_4d[ilon, ilat, ilay, it]
            end
        end

        t_lev = zeros(FT, nlev, ncol)
        for icol in 1:ncol
            for ilev in 2:nlay
                t_lev[ilev, icol] = (t_lay[ilev - 1, icol] + t_lay[ilev, icol]) / FT(2)
            end
            t_lev[1, icol]    = t_lay[1, icol]    + (t_lay[1, icol]    - t_lev[2, icol])
            t_lev[nlev, icol] = t_lay[nlay, icol] + (t_lay[nlay, icol] - t_lev[nlay, icol])
        end

        t_sfc = zeros(FT, ncol)
        for ilat in 1:nlat, ilon in 1:nlon
            t_sfc[(ilat - 1) * nlon + ilon] = TS_3d[ilon, ilat, it]
        end

        vmrat = zeros(FT, ngas, nlay, ncol)
        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            for ilay in 1:nlay
                vmrat[idx_gases["h2o"], ilay, icol] = max(FT(0), AVGW_4d[ilon, ilat, ilay, it])
                vmrat[idx_gases["o3"],  ilay, icol] = max(FT(0), O3_4d[ilon,   ilat, ilay, it])
            end
        end
        vmrat[idx_gases["co2"], :, :] .= FT(348e-6)
        vmrat[idx_gases["ch4"], :, :] .= FT(1650e-9)
        vmrat[idx_gases["n2o"], :, :] .= FT(306e-9)
        vmrat[idx_gases["n2"],  :, :] .= FT(0.7808)
        vmrat[idx_gases["o2"],  :, :] .= FT(0.2095)
        haskey(idx_gases, "co") && (vmrat[idx_gases["co"], :, :] .= FT(0))
        vmr = Vmr(DA(vmrat))

        aero_mass_arr = zeros(FT, n_aerosols, nlay, ncol)
        aero_size_arr = zeros(FT, n_aerosize, nlay, ncol)
        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            for ilay in 1:nlay
                dz = BXHEIGHT[ilon, ilat, ilay, it]
                for (ibin, aidx) in enumerate(dust_aeroidx)
                    mc = dust[ibin][ilon, ilat, ilay, it] * dz * FT(1e-9)
                    aero_mass_arr[aidx, ilay, icol] = mc
                    aero_size_arr[idx_aerosize[aidx], ilay, icol] = bin_radii[ibin]
                end
                for (ibin, aidx) in enumerate(salt_aeroidx)
                    mc = salt[ibin][ilon, ilat, ilay, it] * dz * FT(1e-9)
                    aero_mass_arr[aidx, ilay, icol] = mc
                    aero_size_arr[idx_aerosize[aidx], ilay, icol] = bin_radii[ibin]
                end
                aero_mass_arr[idx_aerosol["sulfate"],          ilay, icol] = SO4_4d[ilon, ilat, ilay, it] * dz * FT(1e-9)
                aero_mass_arr[idx_aerosol["black_carbon_rh"],  ilay, icol] = BCPI[ilon, ilat, ilay, it]   * dz * FT(1e-9)
                aero_mass_arr[idx_aerosol["black_carbon"],     ilay, icol] = BCPO[ilon, ilat, ilay, it]   * dz * FT(1e-9)
                aero_mass_arr[idx_aerosol["organic_carbon_rh"],ilay, icol] = OCPI[ilon, ilat, ilay, it]   * dz * FT(1e-9)
                aero_mass_arr[idx_aerosol["organic_carbon"],   ilay, icol] = OCPO[ilon, ilat, ilay, it]   * dz * FT(1e-9)
            end
        end

        aerosol_state = AerosolState(
            DA{FT}(zeros(FT, ncol)), DA{FT}(zeros(FT, ncol)),
            DA{Bool}(undef, nlay, ncol),
            DA(aero_size_arr), DA(aero_mass_arr),
        )
        cloud_state = CloudState(
            DA(zeros(FT, nlay, ncol)), DA(zeros(FT, nlay, ncol)),
            DA(zeros(FT, nlay, ncol)), DA(zeros(FT, nlay, ncol)),
            DA(zeros(FT, nlay, ncol)),
            DA(zeros(Bool, nlay, ncol)), DA(zeros(Bool, nlay, ncol)),
            MaxRandomOverlap(), 2,
        )

        p_lay_da = DA(p_lay); p_lev_da = DA(p_lev)
        t_lay_da = DA(t_lay); t_lev_da = DA(t_lev); t_sfc_da = DA(t_sfc)
        col_dry  = DA{FT, 2}(undef, nlay, ncol)
        rel_hum  = DA{FT, 2}(undef, nlay, ncol)
        vmr_h2o  = view(vmr.vmr, idx_gases["h2o"], :, :)
        compute_col_gas!(device, p_lev_da, col_dry, param_set, vmr_h2o, nothing)
        compute_relative_humidity!(device, rel_hum, p_lay_da, t_lay_da, param_set, vmr_h2o)

        layerdata = similar(p_lay_da, 4, nlay, ncol)
        layerdata[1, :, :] .= col_dry
        layerdata[2, :, :] .= p_lay_da
        layerdata[3, :, :] .= t_lay_da
        layerdata[4, :, :] .= rel_hum

        as = AtmosphericState(nothing, nothing, layerdata, p_lev_da, t_lev_da, t_sfc_da,
                              vmr, cloud_state, aerosol_state)

        sfc_emis        = DA{FT, 2}(undef, nbnd_lw, ncol); sfc_emis .= FT(0.98)
        sfc_alb_direct  = DA{FT, 2}(undef, nbnd_sw, ncol)
        sfc_alb_diffuse = DA{FT, 2}(undef, nbnd_sw, ncol)
        cos_zenith_arr  = DA{FT, 1}(undef, ncol)
        irrad           = DA{FT, 1}(undef, ncol)
        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            alb  = max(FT(0.06), ALBD_3d[ilon, ilat, it])
            sfc_alb_direct[:, icol]  .= alb
            sfc_alb_diffuse[:, icol] .= alb
            cos_zenith_arr[icol] = max(FT(0.01), SUNCOS_3d[ilon, ilat, it])
        end
        irrad .= FT(lookup_sw.solar_src_tot)

        grid_params = RRTMGPGridParams(FT; context, nlay, ncol)
        slv_lw = TwoStreamLWRTE(grid_params; params = param_set, sfc_emis, inc_flux = nothing)
        slv_sw = TwoStreamSWRTE(grid_params;
            cos_zenith = cos_zenith_arr, toa_flux = irrad,
            sfc_alb_direct, inc_flux_diffuse = nothing, sfc_alb_diffuse)

        solve_lw!(slv_lw, as, lookup_lw, lookup_lw_cld, lookup_lw_aero, nothing)
        solve_sw!(slv_sw, as, lookup_sw, lookup_sw_cld, lookup_sw_aero, nothing)

        fu_lw = Array(slv_lw.flux.flux_up); fd_lw = Array(slv_lw.flux.flux_dn)
        fn_lw = Array(slv_lw.flux.flux_net)
        fu_sw = Array(slv_sw.flux.flux_up); fd_sw = Array(slv_sw.flux.flux_dn)
        fn_sw = Array(slv_sw.flux.flux_net)

        for ilat in 1:nlat, ilon in 1:nlon
            icol = (ilat - 1) * nlon + ilon
            flux_up_lw_out[ilon, ilat, :, it]  = fu_lw[:, icol]
            flux_dn_lw_out[ilon, ilat, :, it]  = fd_lw[:, icol]
            flux_net_lw_out[ilon, ilat, :, it] = fn_lw[:, icol]
            flux_up_sw_out[ilon, ilat, :, it]  = fu_sw[:, icol]
            flux_dn_sw_out[ilon, ilat, :, it]  = fd_sw[:, icol]
            flux_net_sw_out[ilon, ilat, :, it] = fn_sw[:, icol]
        end
    end

    mkpath(output_dir)
    outfile = joinpath(output_dir, "radiative_fluxes_$(datestr).nc")
    ds_out  = Dataset(outfile, "c")
    defDim(ds_out, "lon", nlon); defDim(ds_out, "lat", nlat)
    defDim(ds_out, "lev", nlev); defDim(ds_out, "time", ntime)
    v = defVar(ds_out, "lon", FT, ("lon",)); v.attrib["units"] = "degrees_east";  v[:] = lon_vals
    v = defVar(ds_out, "lat", FT, ("lat",)); v.attrib["units"] = "degrees_north"; v[:] = lat_vals
    for (name, data, desc) in [
        ("lw_flux_up",  flux_up_lw_out,  "Longwave upward flux"),
        ("lw_flux_dn",  flux_dn_lw_out,  "Longwave downward flux"),
        ("lw_flux_net", flux_net_lw_out, "Longwave net flux"),
        ("sw_flux_up",  flux_up_sw_out,  "Shortwave upward flux"),
        ("sw_flux_dn",  flux_dn_sw_out,  "Shortwave downward flux"),
        ("sw_flux_net", flux_net_sw_out, "Shortwave net flux"),
    ]
        v = defVar(ds_out, name, FT, ("lon", "lat", "lev", "time"))
        v.attrib["units"] = "W m-2"; v.attrib["long_name"] = desc
        v[:, :, :, :] = data
    end
    close(ds_out)
    return outfile
end

# ── Main: load lookups once, then loop over all dates ────────────────────────
function main()
    gc_dir    = length(ARGS) >= 1 ? ARGS[1] :
        "/home/jyang/mnemo-data/Iran/Hormuz/GC_2026Met_2026E_2026Dust"
    aero5_dir = length(ARGS) >= 2 ? ARGS[2] :
        joinpath(gc_dir, "RT_aerosol_5bins_lognormal_gaussian")
    out_dir   = length(ARGS) >= 3 ? ARGS[3] :
        "/home/jyang/mnemo-data/Iran/Hormuz/RT_output/2026Met_2026E_2026Dust"

    FT      = Float64
    context = ClimaComms.context()
    device  = ClimaComms.device(context)
    DA      = ClimaComms.array_type(device)

    overrides = (; grav = 9.80665, molmass_dryair = 0.028964, molmass_water = 0.018016)
    param_set = RRTMGPParameters(FT, overrides)

    println("Loading RRTMGP lookup tables ...")
    (lookup_lw, lookup_lw_cld, lookup_lw_aero,
     lookup_sw, lookup_sw_cld, lookup_sw_aero,
     idx_gases, idx_aerosol, idx_aerosize) = load_lookups(FT, DA)
    println("Lookup tables loaded.\n")

    all_dates = sort([
        match(r"StateMet\.(\d{8})_0000z", basename(f)).captures[1]
        for f in readdir(gc_dir, join=true)
        if occursin(r"GEOSChem\.StateMet\.\d{8}_0000z\.nc4", basename(f))
    ])

    println("Found $(length(all_dates)) dates: $(first(all_dates)) … $(last(all_dates))")

    completed = 0
    skipped   = 0
    failed    = 0

    for (i, datestr) in enumerate(all_dates)
        outfile = joinpath(out_dir, "radiative_fluxes_$(datestr).nc")
        if isfile(outfile)
            println("[$i/$(length(all_dates))] $datestr — already done, skipping")
            skipped += 1
            continue
        end
        println("[$i/$(length(all_dates))] $datestr ...")
        t0 = time()
        try
            process_date(datestr, gc_dir, aero5_dir, out_dir,
                lookup_lw, lookup_lw_cld, lookup_lw_aero,
                lookup_sw, lookup_sw_cld, lookup_sw_aero,
                idx_gases, idx_aerosol, idx_aerosize,
                param_set, context, device, DA, FT)
            elapsed = round(time() - t0, digits=1)
            println("  → saved in $(elapsed)s")
            completed += 1
        catch e
            println("  ERROR: $e")
            failed += 1
        end
    end

    println("\nDone. completed=$completed  skipped=$skipped  failed=$failed")
end

main()
