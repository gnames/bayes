package bayes

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"github.com/gnames/bayes/ent/bayesdump"
	ft "github.com/gnames/bayes/ent/feature"
)

// Dump serializes a Bayes object into a JSON format.
func (nb *bayes) Dump() ([]byte, error) {
	return json.MarshalIndent(nb, "", "  ")
}

// Load deserializes a JSON text into Bayes object. Any data the object
// had before, from training or from another Load, is replaced.
func (nb *bayes) Load(dump []byte) error {
	r := bytes.NewReader(dump)
	return json.NewDecoder(r).Decode(nb)
}

// MarshalJSON serializes a NaiveBayes object to JSON.
func (nb *bayes) MarshalJSON() ([]byte, error) {
	res := nb.Inspect()
	return json.Marshal(&res)
}

// Inspect converts private data of the Bayes object into a BayesDump
// object, that is easy to print or serialize.
func (nb *bayes) Inspect() bayesdump.BayesDump {
	ls := make([]string, len(nb.classes))
	for i, v := range nb.classes {
		ls[i] = string(v)
	}

	lfs := make(map[string]int)
	for k, v := range nb.classCases {
		lfs[string(k)] = v
	}

	ffs := make(map[string]map[string]map[string]int)
	for fk, fv := range nb.featureCases {
		if _, ok := ffs[string(fk.Name)]; !ok {
			val1 := make(map[string]map[string]int)
			ffs[string(fk.Name)] = val1
		}
		if _, ok := ffs[string(fk.Name)][string(fk.Value)]; !ok {
			val2 := make(map[string]int)
			ffs[string(fk.Name)][string(fk.Value)] = val2
		}
		for lk, v := range fv {
			ffs[string(fk.Name)][string(fk.Value)][string(lk)] = v
		}
	}
	return bayesdump.BayesDump{
		Classes:      ls,
		CasesTotal:   nb.casesTotal,
		ClassCases:   lfs,
		FeatureCases: ffs,
	}
}

// UnmarshalJSON deserializes JSON data to a NaiveBayes object. It returns
// an error if the data are not consistent, and then leaves the object
// unchanged.
func (nb *bayes) UnmarshalJSON(data []byte) error {
	var res bayesdump.BayesDump
	if err := json.Unmarshal(data, &res); err != nil {
		return err
	}

	tmp, err := fromDump(res)
	if err != nil {
		return fmt.Errorf("invalid bayes dump: %w", err)
	}
	*nb = *tmp
	return nil
}

// fromDump creates a bayes object from a dump and checks that the data
// are consistent: every class is not empty, is listed once and has cases,
// the total
// number of cases is the sum of the class cases, and feature cases belong
// to known classes and are not negative.
func fromDump(res bayesdump.BayesDump) (*bayes, error) {
	if len(res.Classes) == 0 {
		return nil, errors.New("there are no classes")
	}

	nb := &bayes{
		classes:      make([]ft.Class, len(res.Classes)),
		classCases:   make(map[ft.Class]int, len(res.ClassCases)),
		featureCases: make(map[ft.Feature]map[ft.Class]int),
	}

	for i, v := range res.Classes {
		nb.classes[i] = ft.Class(v)
	}
	slices.Sort(nb.classes)
	if nb.classes[0] == "" {
		return nil, errors.New("there is an empty class")
	}
	for i := 1; i < len(nb.classes); i++ {
		if nb.classes[i] == nb.classes[i-1] {
			return nil, fmt.Errorf("class '%s' is listed twice", nb.classes[i])
		}
	}

	if len(res.ClassCases) != len(nb.classes) {
		return nil, fmt.Errorf(
			"%d classes, but cases for %d classes",
			len(nb.classes), len(res.ClassCases),
		)
	}
	var total int
	for _, class := range nb.classes {
		v, ok := res.ClassCases[string(class)]
		if !ok {
			return nil, fmt.Errorf("no cases for class '%s'", class)
		}
		if v <= 0 {
			return nil, fmt.Errorf("class '%s' has %d cases", class, v)
		}
		nb.classCases[class] = v
		total += v
	}
	if total != res.CasesTotal {
		return nil, fmt.Errorf(
			"casesTotal is %d, but classes have %d cases",
			res.CasesTotal, total,
		)
	}
	nb.casesTotal = total

	for k1, v1 := range res.FeatureCases {
		name := ft.Name(k1)
		for k2, v2 := range v1 {
			f := ft.Feature{Name: name, Value: ft.Value(k2)}
			nb.featureCases[f] = make(map[ft.Class]int, len(v2))
			for k3, v3 := range v2 {
				class := ft.Class(k3)
				if _, ok := nb.classCases[class]; !ok {
					return nil, fmt.Errorf(
						"feature '%s: %s' has unknown class '%s'",
						f.Name, f.Value, class,
					)
				}
				if v3 < 0 {
					return nil, fmt.Errorf(
						"feature '%s: %s' has %d cases for class '%s'",
						f.Name, f.Value, v3, class,
					)
				}
				nb.featureCases[f][class] = v3
			}
		}
	}

	nb.featTotal()
	return nb, nil
}
