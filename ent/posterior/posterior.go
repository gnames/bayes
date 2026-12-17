// Package posterior contains the results of the posterior odds calculation.
package posterior

import ft "github.com/gnames/bayes/ent/feature"

// Odds are calculated posterior odds to classify an entity according to
// all the used features it contains.
//
// MaxOdds provides the best odds calculated for an entity and
// MaxClass provide the category with the best odds. This class is
// the desired classification result.
type Odds struct {
	// ClassOdds provide odds for each class.
	ClassOdds map[ft.Class]float64

	// MaxClass is the class with the best odds.
	MaxClass ft.Class

	// MaxOdds is the odds of the MaxClass
	MaxOdds float64

	// PriorOdds are the prior odds used for each class. It is nil if
	// prior odds were ignored.
	PriorOdds map[ft.Class]float64

	// ClassCases are the number of cases per class that were used to
	// calculate prior odds.
	ClassCases

	// Likelihoods are the likelihoods of every feature for every class.
	Likelihoods
}

// ClassCases is the number of cases per each class. They are used for the
// final calculation of the prior odds.
type ClassCases map[ft.Class]int

// Likelihoods are the odds for each feature for every class.
// The product of the prior odds and all the likelihoods of a class is the
// final odds for the class.
type Likelihoods map[ft.Class]map[ft.Feature]float64
