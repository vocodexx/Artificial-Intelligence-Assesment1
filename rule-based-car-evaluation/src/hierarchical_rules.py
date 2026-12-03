from src.validation import validate_car

CONFIGURATIONS = ['H0', 'H1', 'H2', 'H3']


def hierarchical_decision(car, configuration='H0'):
    """Return the predicted label and first matching rule identifier."""
    validate_car(car)
    if configuration not in CONFIGURATIONS:
        raise ValueError('Unknown hierarchical configuration')
    buying, maint = car['buying'], car['maint']
    doors, persons = car['doors'], car['persons']
    boot, safety = car['lug_boot'], car['safety']
    affordable = buying in {'low', 'med'} and maint in {'low', 'med'}
    expensive = buying in {'high', 'vhigh'} and maint in {'high', 'vhigh'}
    any_expensive = buying in {'high', 'vhigh'} or maint in {'high', 'vhigh'}
    at_least_one_low = buying == 'low' or maint == 'low'
    # Only the specified rule changes in each candidate.
    rejection_cost = any_expensive if configuration == 'H1' else expensive
    vgood_cost = affordable and (configuration != 'H2' or at_least_one_low)
    good_cost = affordable and (configuration != 'H3' or at_least_one_low)
    if safety == 'low':
        return 'unacc', 'H1'
    elif persons == '2':
        return 'unacc', 'H2'
    elif rejection_cost and (safety == 'med' or boot == 'small'):
        return 'unacc', 'H3'
    elif safety == 'high' and vgood_cost and (
        boot == 'big' or (boot == 'med' and doors in {'4', '5more'})
    ):
        return 'vgood', 'H4'
    elif good_cost and (safety == 'high' or (safety == 'med' and boot != 'small')):
        return 'good', 'H5'
    elif safety == 'med' and boot == 'small' and doors in {'2', '3'}:
        return 'unacc', 'H6'
    else:
        return 'acc', 'H7'


def hierarchical_classify(car, configuration='H0'):
    return hierarchical_decision(car, configuration)[0]
