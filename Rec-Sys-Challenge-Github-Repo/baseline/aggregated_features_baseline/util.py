def convertSecondsToTimeUnit(seconds, unit):
    if unit == 'seconds':
        return seconds
    elif unit == 'minutes':
        return seconds / 60.0
    elif unit == 'hours':
        return seconds / 3600.0
    elif unit == 'days':
        return seconds / 86400.0
    else:
        raise ValueError(f"Unsupported time unit: {unit}")