from src.validation import validate_car

# Keys are in the same order as the attribute rating tables.
ATTRIBUTES = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety']
WEIGHT_CONFIGS = {
    'W0': dict(zip(ATTRIBUTES, [20, 20, 10, 15, 10, 25])),
    'W1': dict(zip(ATTRIBUTES, [15, 15, 10, 15, 10, 35])),
    'W2': dict(zip(ATTRIBUTES, [25, 25, 10, 10, 10, 20])),
    'W3': dict(zip(ATTRIBUTES, [15, 15, 15, 20, 15, 20])),
}
RATINGS = {
    'buying': {'vhigh': 0, 'high': 1, 'med': 2, 'low': 3},
    'maint': {'vhigh': 0, 'high': 1, 'med': 2, 'low': 3},
    'doors': {'2': 0, '3': 1, '4': 3, '5more': 3},
    'persons': {'2': 0, '4': 2, 'more': 3},
    'lug_boot': {'small': 0, 'med': 2, 'big': 3},
    'safety': {'low': 0, 'med': 1, 'high': 3},
}


def calculate_score(car, configuration='W0'):
    validate_car(car)
    if configuration not in WEIGHT_CONFIGS:
        raise ValueError('Unknown weighted configuration')
    weights = WEIGHT_CONFIGS[configuration]
    return sum(weights[a] * RATINGS[a][car[a]] for a in ATTRIBUTES)


def classify_score(score):
    if not 0 <= score <= 300:
        raise ValueError('Score must be between 0 and 300')
    if score >= 255:
        return 'vgood'
    elif score >= 210:
        return 'good'
    elif score >= 150:
        return 'acc'
    else:
        return 'unacc'


def weighted_decision(car, configuration='W0'):
    """Return predicted label, score (None for an override), and reason."""
    validate_car(car)
    if configuration not in WEIGHT_CONFIGS:
        raise ValueError('Unknown weighted configuration')
    if car['safety'] == 'low':
        return 'unacc', None, 'low safety'
    elif car['persons'] == '2':
        return 'unacc', None, 'capacity of 2'
    # Input is already validated above; avoid redundant validation in inference.
    weights = WEIGHT_CONFIGS[configuration]
    score = sum(weights[a] * RATINGS[a][car[a]] for a in ATTRIBUTES)
    return classify_score(score), score, 'score threshold'


def weighted_classify(car, configuration='W0'):
    return weighted_decision(car, configuration)[0]
