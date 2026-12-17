// Package output contains helpers to make results of odds calculation
// JSON friendly.
package output

import (
	"encoding/json"
	"fmt"
	"sort"

	"github.com/gnames/bayes/ent/posterior"
)

// OddsDetails maps a feature description ('name: value') to its likelihood
// for a particular class.
type OddsDetails map[string]float64

// New creates OddsDetails for the class cl from the likelihoods of the
// given posterior odds.
func New(odds posterior.Odds, cl string) OddsDetails {
	res := make(OddsDetails)
	for class, fval := range odds.Likelihoods {
		if string(class) != cl {
			continue
		}
		for k, v := range fval {
			str := fmt.Sprintf("%s: %s", k.Name, k.Value)
			res[str] = v
		}
	}
	return res
}

// oddsOutput is a JSON representation of one element of OddsDetails.
type oddsOutput struct {
	Feature string  `json:"feature"`
	Odds    float64 `json:"odds"`
}

// MarshalJSON serializes OddsDetails into a JSON array of features and
// their odds, sorted by odds in descending order.
func (od OddsDetails) MarshalJSON() ([]byte, error) {
	odds := make([]oddsOutput, len(od))

	var i int
	for k, v := range od {
		odds[i] = oddsOutput{k, v}
		i++
	}

	sort.Slice(odds, func(i, j int) bool {
		return odds[i].Odds > odds[j].Odds
	})

	return json.Marshal(odds)
}

// UnmarshalJSON deserializes a JSON array of features and their odds into
// OddsDetails.
func (od *OddsDetails) UnmarshalJSON(data []byte) error {
	var odds []oddsOutput
	if err := json.Unmarshal(data, &odds); err != nil {
		return err
	}

	res := make(OddsDetails, len(odds))
	for _, v := range odds {
		res[v.Feature] = v.Odds
	}
	*od = res

	return nil
}
