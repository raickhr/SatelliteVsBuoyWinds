def get_fileName_prefix(lon, lat):
    if lat < 0:
        latUnits = 'S'
    else:
        latUnits = 'N'

    if lon < 0:
        lonUnits = 'W'
    else:
        lonUnits = 'E'
    prefix = f'T_{abs(lat):02d}{latUnits}_{abs(lon):03d}{lonUnits}'
    return prefix