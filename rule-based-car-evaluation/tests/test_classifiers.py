from itertools import product
import pytest
from src.validation import VALID_VALUES, LABELS
from src.hierarchical_rules import hierarchical_classify, hierarchical_decision, CONFIGURATIONS
from src.weighted_rules import weighted_classify, calculate_score, classify_score, WEIGHT_CONFIGS, RATINGS

CAR = dict(buying='low', maint='low', doors='4', persons='more', lug_boot='big', safety='high')

@pytest.mark.parametrize('changes, expected', [({'safety':'low'}, 'unacc'), ({'persons':'2'}, 'unacc'), ({}, 'vgood')])
def test_shared_cases(changes, expected):
    car = CAR | changes
    assert hierarchical_classify(car) == expected
    assert weighted_classify(car) == expected

@pytest.mark.parametrize('score, label', [(0,'unacc'),(149,'unacc'),(150,'acc'),(209,'acc'),(210,'good'),(254,'good'),(255,'vgood'),(300,'vgood')])
def test_threshold(score, label):
    assert classify_score(score) == label

@pytest.mark.parametrize('score', [-1,301])
def test_invalid_score(score):
    with pytest.raises(ValueError):
        classify_score(score)

@pytest.mark.parametrize('classifier', [hierarchical_classify, weighted_classify])
@pytest.mark.parametrize('change', [{'safety':'unknown'}, {'doors':4}, {'persons':None}, {'maint':[]}])
def test_invalid_value(classifier, change):
    with pytest.raises(ValueError):
        classifier(CAR | change)

@pytest.mark.parametrize('classifier', [hierarchical_classify, weighted_classify])
def test_missing(classifier):
    car = CAR.copy(); del car['buying']
    with pytest.raises(ValueError):
        classifier(car)


def test_rule_priority():
    assert hierarchical_decision(CAR) == ('vgood','H4')
    assert hierarchical_decision(CAR | {'safety':'low','persons':'2'}) == ('unacc','H1')


def test_worked_example():
    car = CAR | {'buying':'high','maint':'high'}
    assert calculate_score(car) == 220
    assert hierarchical_classify(car) == 'acc'
    assert weighted_classify(car) == 'good'


def test_all_input_combinations():
    attributes = list(VALID_VALUES)
    observed = {c:set() for c in CONFIGURATIONS + list(WEIGHT_CONFIGS)}
    for values in product(*(sorted(VALID_VALUES[a]) for a in attributes)):
        car = dict(zip(attributes, values))
        for c in CONFIGURATIONS:
            label = hierarchical_classify(car,c)
            assert label in LABELS and hierarchical_classify(car,c) == label
            if car['safety']=='low' or car['persons']=='2': assert label=='unacc'
            observed[c].add(label)
        for c,w in WEIGHT_CONFIGS.items():
            assert sum(w.values())==100
            assert 0 <= calculate_score(car,c) <= 300
            label = weighted_classify(car,c)
            assert label in LABELS and weighted_classify(car,c) == label
            if car['safety']=='low' or car['persons']=='2': assert label=='unacc'
            observed[c].add(label)
    assert all(labels == set(LABELS) for labels in observed.values())
