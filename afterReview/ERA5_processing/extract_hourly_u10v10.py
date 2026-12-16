import xarray as xr
import numpy as np
from utils import *

from datetime import datetime, timedelta


u10_foldLoc = '/proj/cmip6/data/era5/reanalysis/single-levels/1hr/10m_u_component_of_wind'
v10_foldLoc = '/proj/cmip6/data/era5/reanalysis/single-levels/1hr/10m_u_component_of_wind'

start_date = datetime(1999,1,1)
end_date = datetime(2020,1,1)

latList = [-9, -8, -5, -2, 0, 2, 5, 8, 9]
lonList = [-95, -110, -125, -140, -155, -170, -180, 165]

thisDate = start_date

for lat in latList:
    for lon in lonList:
        writeFileName = get_fileName_prefix(lon, lat) + 'u10_v10_winds_ERA5.nc'
        
        while thisDate <= end_date:
            year = thisDate.year
            month = thisDate.month
            day = thisDate.day
            
            ufile = u10_foldLoc + f'{year:04d}-{month:02d}-{day:02d}_10m_u_component_of_wind.nc'
            vfile = v10_foldLoc + f'{year:04d}-{month:02d}-{day:02d}_10m_v_component_of_wind.nc'

            ds1 = xr.open_dataset(ufile)
            ds2 = xr.open_dataset(vfile)

    

