// Package output contains helpers to make results of odds calculation
// JSON friendly.
package output

import (
	"encoding/json"
	"fmt"
	"sort"

	ft "github.com/gnames/bayes/ent/feature"
	"github.com/gnames/bayes/ent/posterior"
)

// PriorOddsKey is the key of the prior odds in OddsDetails. Keys of
// features always contain ': ', so they never clash with it.
const PriorOddsKey = "priorOdds"

// OddsDetails maps a feature description ('name: value') to its likelihood
// for a particular class. If prior odds were used, they are kept under
// PriorOddsKey. The product of all values is the posterior odds of the
// class.
type OddsDetails map[string]float64

// New creates OddsDetails for the class cl from the prior odds and the
// likelihoods of the given posterior odds.
func New(odds posterior.Odds, cl string) OddsDetails {
	class := ft.Class(cl)
	res := make(OddsDetails, len(odds.Likelihoods[class])+1)
	if po, ok := odds.PriorOdds[class]; ok {
		res[PriorOddsKey] = po
	}
	for k, v := range odds.Likelihoods[class] {
		str := fmt.Sprintf("%s: %s", k.Name, k.Value)
		res[str] = v
	}
	return res
}

// oddsOutput is a JSON representation of one element of OddsDetails.
type oddsOutput struct {
	Feature string  `json:"feature"`
	Odds    float64 `json:"odds"`
}

// MarshalJSON serializes OddsDetails into a JSON array of features and
// their odds, sorted by odds in descending order. Features with the same
// odds are sorted by name, so the output is always the same.
func (od OddsDetails) MarshalJSON() ([]byte, error) {
	odds := make([]oddsOutput, len(od))

	var i int
	for k, v := range od {
		odds[i] = oddsOutput{k, v}
		i++
	}

	sort.Slice(odds, func(i, j int) bool {
		if odds[i].Odds != odds[j].Odds {
			return odds[i].Odds > odds[j].Odds
		}
		return odds[i].Feature < odds[j].Feature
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
