"""The ERA5 variables, grids and file names that all workloads share."""

from calendar import isleap
from dataclasses import dataclass

LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
YEARS = range(1979, 2019)
HOURS_PER_FILE = 6
INTERVALS = (6, 12, 24)


def _per_level(name: str) -> list[str]:
    return [f"{name}_{level}" for level in LEVELS]


SURFACE_WEIGHTS = {
    "2m_temperature": 1.0,
    "10m_u_component_of_wind": 0.1,
    "10m_v_component_of_wind": 0.1,
    "mean_sea_level_pressure": 0.1,
}
PROFILES = (
    "geopotential",
    "u_component_of_wind",
    "v_component_of_wind",
    "temperature",
    "specific_humidity",
)
LOSS_WEIGHTS = SURFACE_WEIGHTS | {
    f"{name}_{level}": level / sum(LEVELS) for name in PROFILES for level in LEVELS
}
TRAINING_VARIABLES = tuple(LOSS_WEIGHTS)

_COMMON = (
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "10m_wind_speed",
    "angle_of_sub_gridscale_orography",
    *_per_level("geopotential"),
    "geopotential_at_surface",
    "high_vegetation_cover",
    "lake_cover",
    "land_sea_mask",
    "low_vegetation_cover",
    "mean_sea_level_pressure",
    "sea_ice_cover",
    "sea_surface_temperature",
    "slope_of_sub_gridscale_orography",
    "soil_type",
    *_per_level("specific_humidity"),
    "standard_deviation_of_filtered_subgrid_orography",
    "standard_deviation_of_orography",
    "surface_pressure",
    *_per_level("temperature"),
    "total_cloud_cover",
    "total_column_water_vapour",
    "total_precipitation_6hr",
    "type_of_high_vegetation",
    "type_of_low_vegetation",
    *_per_level("u_component_of_wind"),
    *_per_level("v_component_of_wind"),
    *_per_level("vertical_velocity"),
    *_per_level("wind_speed"),
)
_ONLY_LARGE = (
    "lake_depth",
    "mean_surface_latent_heat_flux",
    "mean_surface_net_long_wave_radiation_flux",
    "mean_surface_net_short_wave_radiation_flux",
    "mean_surface_sensible_heat_flux",
    "mean_top_downward_short_wave_radiation_flux",
    "mean_top_net_long_wave_radiation_flux",
    "mean_top_net_short_wave_radiation_flux",
    "skin_temperature",
    "snow_depth",
    "toa_incident_solar_radiation",
    "toa_incident_solar_radiation_6hr",
    "toa_incident_solar_radiation_12hr",
    "toa_incident_solar_radiation_24hr",
    "total_precipitation_12hr",
    "total_precipitation_24hr",
)


@dataclass(frozen=True)
class Grid:
    shape: tuple[int, int]
    variables: tuple[str, ...]
    files_per_year: int

    def file_names(self, years: list[int]) -> list[str]:
        return [
            f"{year}_{index:04}.h5"
            for year in years or YEARS
            for index in range(self.files_per_year + 4 * isleap(year))
        ]


GRIDS = {
    "sm": Grid((32, 64), _COMMON, 1458),
    "lg": Grid((721, 1440), _COMMON + _ONLY_LARGE, 1460),
}
