package bayes

import (
	"github.com/gnames/bayes/ent/bayesdump"
	ft "github.com/gnames/bayes/ent/feature"
	"github.com/gnames/bayes/ent/posterior"
)

// Trainer interface provides methods for training Bayes object to
// data from the training set.
type Trainer interface {
	// Train collects data from the training set, where every element
	// contains a class and features of one training case. It returns an
	// error if a case has an empty class.
	Train([]ft.ClassFeatures) error
}

// Serializer provides methods for dumping data from Bayes object to
// a slice of bytes, and rebuilding Bayes object from such data.
type Serializer interface {
	// Inspect returns back simplified and publicly accessed information that
	// is normally private for Bayes object.
	Inspect() bayesdump.BayesDump
	// Load takes a slice of bytes created by Dump and replaces the data of
	// the Bayes instance with it.
	Load([]byte) error
	// Dump takes the internal data of a Bayes instance, converts it to
	// bayesdump.BayesDump and serializes it to JSON.
	Dump() ([]byte, error)
}

// Calc provides methods for calculating Prior and Posterior Odds from
// new data, allowing to classify the data according to its features.
type Calc interface {
	// PriorOdds method returns Odds from the training.
	PriorOdds(ft.Class) (float64, error)
	// PosteriorOdds uses a set of features to determine which class they
	// most probably belong to.
	PosteriorOdds([]ft.Feature, ...Option) (posterior.Odds, error)
	// Likelihood gives an isolated likelihood of a feature.
	Likelihood(ft.Feature, ft.Class) (float64, error)
}

// Bayes interface uses Bayes algorithm for calculation of the posterior and
// prior odds. For training it takes manually curated data packed into
// features, and allows to serialize and deserialize the data.
type Bayes interface {
	Trainer
	Serializer
	Calc
}
