VALID_VALUES = {
    'buying': {'vhigh', 'high', 'med', 'low'},
    'maint': {'vhigh', 'high', 'med', 'low'},
    'doors': {'2', '3', '4', '5more'},
    'persons': {'2', '4', 'more'},
    'lug_boot': {'small', 'med', 'big'},
    'safety': {'low', 'med', 'high'},
}
LABELS = ['unacc', 'acc', 'good', 'vgood']

def validate_car(car):
    for attribute, allowed in VALID_VALUES.items():
        if attribute not in car:
            raise ValueError(f'Missing attribute: {attribute}')
        if not isinstance(car[attribute], str) or car[attribute] not in allowed:
            raise ValueError(f'Invalid value for {attribute}: {car[attribute]!r}')
