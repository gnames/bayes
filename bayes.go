package bayes

import (
	"errors"
	"fmt"

	ft "github.com/gnames/bayes/ent/feature"
)

// bayes is the default implementation of the Bayes interface. It keeps
// the counts collected during training and uses them to calculate prior
// odds, likelihoods and posterior odds.
type bayes struct {
	// classes are a classifier categories. There must be at least 2 classes.
	classes []ft.Class

	// casesTotal is the number of entries in the training set including
	// all classes.
	casesTotal int

	// classCases is the number of entities per one class.
	classCases map[ft.Class]int

	// featureCases is the number of entities per a particular feature.
	featureCases map[ft.Feature]map[ft.Class]int

	// featureTotal is the number of all entities for a perticular feature.
	featureTotal map[ft.Feature]int
}

// New creates a new instance of Bayes object. This object needs to get data
// from either training or from loading a dump of previous training data.
func New() Bayes {
	nb := &bayes{
		classCases:   make(map[ft.Class]int),
		featureCases: make(map[ft.Feature]map[ft.Class]int),
		featureTotal: make(map[ft.Feature]int),
	}
	return nb
}

// PriorOdds returns prior odds calculated from the training set
func (nb *bayes) PriorOdds(l ft.Class) (float64, error) {
	return odds(l, nb.classCases, nb.casesTotal)
}

// odds calculates odds of the class l using the number of cases per class
// lc and the total number of cases casesTotal. It returns an error if the
// class is unknown or if the odds are infinite.
func odds(
	l ft.Class,
	lc map[ft.Class]int,
	casesTotal int,
) (float64, error) {
	var freq int
	var ok bool
	if freq, ok = lc[l]; !ok {
		return 0, fmt.Errorf("unknown class '%s'", l)
	}
	pL := float64(freq) / float64(casesTotal)
	if pL == 1 || casesTotal == 0 {
		return 0, errors.New("infinite prior odds")
	}
	return pL / (1 - pL), nil
}

// Odds is a placeholder that is not implemented yet. It always returns
// zero odds and a nil error.
func (b *bayes) Odds(lfs ft.ClassFeatures) (float64, error) {
	return 0, nil
}

// checkFeature returns an error if the feature was not seen during training.
func (nb *bayes) checkFeature(f ft.Feature) error {
	var ok bool
	if _, ok = nb.featureCases[f]; !ok {
		return fmt.Errorf("no feature with name '%s' and value '%s'", f.Name, f.Value)
	}
	return nil
}

// checkClass returns an error if the class was not seen during training.
func (nb *bayes) checkClass(l ft.Class) error {
	if _, ok := nb.classCases[l]; !ok {
		return fmt.Errorf("there is no label '%s'", l)
	}
	return nil
}

// featTotal recalculates the total number of cases for every feature across
// all classes and stores them in featureTotal.
func (nb *bayes) featTotal() {
	nb.featureTotal = make(map[ft.Feature]int, len(nb.featureCases))
	for fk, fv := range nb.featureCases {
		for _, v := range fv {
			nb.featureTotal[fk] += v
		}
	}
}
