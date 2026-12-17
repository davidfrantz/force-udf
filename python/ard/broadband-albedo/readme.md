# Broadband shortwave albedo (one band per date)

&copy;
Copyright 2026, Suraj A. Yadav

Computes broadband shortwave surface albedo for every Sentinel-2 Level 2 observation, using the Liang (2001) narrow-to-broadband conversion. The output has one band per input date (albedo x 10000), named `YYYYMMDD ALBEDO` so that FORCE sets the date metadata.

## Run with

- program: ``force-higher-level``
- submodule: ``UDF``
- UDF type: ``PYTHON_TYPE = PIXEL``
- required parameters: ``SENSORS = SEN2A SEN2B`` (or any sensor set that includes the ``BROADNIR`` band)
- required Python libraries: ``numpy``

## Notes

- Uses BLUE, RED, BROADNIR (B8), SWIR1 (B11) and SWIR2 (B12). Dates where any of these is no data stay no data.
- The coefficients were derived for Landsat TM/ETM+. For Sentinel-2-specific coefficients, see Bonafoni & Sekertekin (2020).
- Treats the bottom-of-atmosphere reflectance as Lambertian (no BRDF correction), so values are an approximation of broadband albedo.

## References

- Liang, S. (2001): **Narrowband to broadband conversions of land surface albedo I: Algorithms**. *Remote Sensing of Environment 76(2)*, 213-238; [10.1016/S0034-4257(00)00205-4](https://doi.org/10.1016/S0034-4257(00)00205-4)
- Bonafoni, S., Sekertekin, A. (2020): **Albedo Retrieval From Sentinel-2 by New Narrow-to-Broadband Conversion Coefficients**. *IEEE Geoscience and Remote Sensing Letters 17(9)*, 1618-1622; [10.1109/LGRS.2020.2967085](https://doi.org/10.1109/LGRS.2020.2967085)
