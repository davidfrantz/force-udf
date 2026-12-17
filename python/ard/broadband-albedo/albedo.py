import numpy as np

"""
>>> Copyright (C) 2026, Suraj A. Yadav
"""

# Liang (2001) shortwave narrow-to-broadband coefficients, applied to the
# Sentinel-2 bands that match Landsat TM/ETM+ bands 1, 3, 4, 5 and 7.
BANDS = ('BLUE', 'RED', 'BROADNIR', 'SWIR1', 'SWIR2')
COEF = np.array([0.356, 0.130, 0.373, 0.085, 0.072])
OFFSET = -0.0018 * 10000  # FORCE reflectance is scaled by 10000


def forcepy_init(dates, sensors, bandnames):
    """
    dates:     numpy.ndarray[nDates](int) days since epoch (1970-01-01)
    sensors:   numpy.ndarray[nDates](str)
    bandnames: numpy.ndarray[nBands](str)
    """

    # one output band per input date; FORCE reads the leading YYYYMMDD
    # into the band's date metadata
    epoch = np.datetime64('1970-01-01')
    return [str(epoch + np.timedelta64(int(d), 'D')).replace('-', '') + ' ALBEDO'
            for d in dates]


def forcepy_pixel(inarray, outarray, dates, sensors, bandnames, nodata, nproc):
    """
    inarray:   numpy.ndarray[nDates, nBands, nrows, ncols](Int16), nrows & ncols always 1
    outarray:  numpy.ndarray[nOutBands](Int16) initialized with no data values
    dates:     numpy.ndarray[nDates](int) days since epoch (1970-01-01)
    sensors:   numpy.ndarray[nDates](str)
    bandnames: numpy.ndarray[nBands](str)
    nodata:    int
    nproc:     number of allowed processes/threads (always 1)
    Write results into outarray.
    """

    names = [b.decode() for b in bandnames]  # FORCE passes bytes, e.g. b'BLUE'
    idx = [names.index(b) for b in BANDS]

    refl = inarray[:, idx, 0, 0].astype(np.float64)  # [nDates, 5]
    valid = np.all(refl != nodata, axis=1)
    if not np.any(valid):
        return

    albedo = refl @ COEF + OFFSET  # albedo x 10000
    outarray[valid] = np.round(albedo[valid]).astype(np.int16)
