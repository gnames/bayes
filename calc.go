package bayes

import (
	"errors"
	"fmt"

	ft "github.com/gnames/bayes/ent/feature"
	pst "github.com/gnames/bayes/ent/posterior"
)

// Option changes the calculation of one PosteriorOdds call.
type Option func(*calcOpts)

// calcOpts keeps the options of one PosteriorOdds call. They are not stored
// in the classifier, so one classifier can be used by many goroutines.
type calcOpts struct {
	// classCases provide new prior odds, if not nil.
	classCases map[ft.Class]int

	// casesTotal is the sum of classCases.
	casesTotal int

	// ignorePriorOdds indicates that likelihood will be calculated without
	// taking in account prior odds.
	ignorePriorOdds bool
}

// OptPriorOdds allows dynamical change of prior odds used in calculations.
// Sometimes prior odds during classification event are very different from
// ones acquired during training. If for example 'real' prior odds are 100 times
// larger it means the calculated posterior odds will be 100 times smaller than
// what they are supposed to be. The map must have every trained class, and
// may have other classes too. The counts must not be negative, otherwise
// PosteriorOdds returns an error.
func OptPriorOdds(lc map[ft.Class]int) Option {
	return func(o *calcOpts) {
		o.classCases = lc
		o.casesTotal = 0
		for _, v := range lc {
			o.casesTotal += v
		}
	}
}

// OptIgnorePriorOdds allows to calculate posterior odds using only
// likelihoods of features, without taking prior odds into account. It might
// be needed if prior odds are already accounted for elsewhere. With it
// OptPriorOdds is ignored.
func OptIgnorePriorOdds(b bool) Option {
	return func(o *calcOpts) {
		o.ignorePriorOdds = b
	}
}

// PosteriorOdds is a general function that runs NaiveBayes classifier against
// trained set. It can take a different PriorOdds value to influence
// calculation of the Posterior Odds. It does not change the classifier and
// is safe for concurrent use.
func (nb *bayes) PosteriorOdds(
	fs []ft.Feature,
	opts ...Option,
) (pst.Odds, error) {
	var o calcOpts
	for _, opt := range opts {
		opt(&o)
	}

	if l := len(nb.classes); l < 2 {
		return pst.Odds{}, fmt.Errorf(
			"need at least 2 trained classes, have %d", l,
		)
	}

	lc := nb.classCases
	ct := nb.casesTotal
	if o.classCases != nil && !o.ignorePriorOdds {
		lc = o.classCases
		ct = o.casesTotal
		if err := nb.checkPriorCases(lc); err != nil {
			return pst.Odds{}, fmt.Errorf("prior odds: %w", err)
		}
	}

	return nb.multiPosterior(fs, lc, ct, o.ignorePriorOdds)
}

// checkPriorCases returns an error if the class cases given for prior odds
// have negative counts or miss a trained class.
func (nb *bayes) checkPriorCases(lc map[ft.Class]int) error {
	for class, v := range lc {
		if v < 0 {
			return fmt.Errorf("class '%s' has %d cases", class, v)
		}
	}
	for _, class := range nb.classes {
		if _, ok := lc[class]; !ok {
			return fmt.Errorf("no cases for trained class '%s'", class)
		}
	}
	return nil
}

// noSuchFeature returns true if the feature was not seen during training.
func (nb *bayes) noSuchFeature(f ft.Feature) bool {
	if _, ok := nb.featureCases[f]; ok {
		return false
	}
	return true
}

// multiPosterior calculates posterior odds for every class using the given
// features. Features unknown to the training data are skipped, and a feature
// given more than once is used once. Prior odds are calculated from
// classCases and casesTotal, unless ignorePriorOdds is true. It returns an
// error if none of the features are known.
//
// If several classes have the same highest odds, MaxClass is the first of
// them in alphabetical order.
func (nb *bayes) multiPosterior(
	features []ft.Feature,
	classCases map[ft.Class]int,
	casesTotal int,
	ignorePriorOdds bool,
) (pst.Odds, error) {
	var res pst.Odds

	known := make([]ft.Feature, 0, len(features))
	seen := make(map[ft.Feature]struct{}, len(features))
	for _, f := range features {
		// features are missing if training data did not have their value.
		if nb.noSuchFeature(f) {
			continue
		}
		if _, ok := seen[f]; ok {
			continue
		}
		seen[f] = struct{}{}
		known = append(known, f)
	}
	if len(known) == 0 {
		return res, errors.New("all features are unknown")
	}

	var maxClass ft.Class
	var maxOdds float64
	var priorOdds map[ft.Class]float64
	if !ignorePriorOdds {
		priorOdds = make(map[ft.Class]float64, len(nb.classes))
	}
	oddsPost := make(map[ft.Class]float64, len(nb.classes))
	likelihoods := make(pst.Likelihoods, len(nb.classes))

	// nb.classes are sorted, so the first class wins a tie.
	for i, class := range nb.classes {
		oddsPost[class] = 1
		if !ignorePriorOdds {
			odds, err := odds(class, classCases, casesTotal)
			if err != nil {
				return res, fmt.Errorf("prior odds: %w", err)
			}
			oddsPost[class] = odds
			priorOdds[class] = odds
		}

		likelihoods[class] = make(map[ft.Feature]float64, len(known))
		for _, f := range known {
			lh, err := nb.Likelihood(f, class)
			if err != nil {
				return res, err
			}
			likelihoods[class][f] = lh
			oddsPost[class] *= lh
		}

		if i == 0 || oddsPost[class] > maxOdds {
			maxOdds = oddsPost[class]
			maxClass = class
		}
	}

	// copy classCases, so callers cannot change the classifier's data
	// through the result.
	cc := make(pst.ClassCases, len(classCases))
	for k, v := range classCases {
		cc[k] = v
	}

	p := pst.Odds{
		ClassOdds:   oddsPost,
		MaxClass:    maxClass,
		MaxOdds:     maxOdds,
		PriorOdds:   priorOdds,
		ClassCases:  cc,
		Likelihoods: likelihoods,
	}
	return p, nil
}

// Likelihood calculates the likelihood of a feature for a class, that is
// the ratio of the probability of the feature in the class to the
// probability of the feature in all other classes. Zero counts are replaced
// by 1 to avoid division by zero and zero likelihoods. It returns an error
// if the feature or the class are unknown, or if there are no cases of other
// classes.
func (nb *bayes) Likelihood(
	feature ft.Feature,
	class ft.Class,
) (float64, error) {
	err := nb.checkFeature(feature)
	if err != nil {
		return 0, err
	}
	err = nb.checkClass(class)
	if err != nil {
		return 0, err
	}
	casesRest := nb.casesTotal - nb.classCases[class]
	if casesRest == 0 {
		return 0, fmt.Errorf(
			"cannot calculate likelihood for class '%s': "+
				"there are no cases of other classes", class,
		)
	}

	smooth := 1

	countFeature := nb.featureCases[feature][class]

	countRest := (nb.featureTotal[feature] - countFeature)

	// crude smoothing to prevent fails for very unlikely cases.
	if countFeature == 0 {
		countFeature = smooth
	}

	if countRest == 0 {
		countRest = smooth
	}
	// end crude smoothing

	pFeature := float64(countFeature) / float64(nb.classCases[class])
	pRest := float64(countRest) / float64(casesRest)
	return pFeature / pRest, nil
}
