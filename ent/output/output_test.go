package output_test

import (
	"encoding/json"
	"testing"

	ft "github.com/gnames/bayes/ent/feature"
	"github.com/gnames/bayes/ent/output"
	"github.com/gnames/bayes/ent/posterior"
	"github.com/stretchr/testify/assert"
)

func TestMarshal(t *testing.T) {
	assert := assert.New(t)

	odds := output.OddsDetails{
		"one":   44.0,
		"two":   0,
		"three": 51.00332,
		"four":  12.112,
		"b":     12.112,
		"a":     12.112,
	}
	exp := `[{"feature":"three","odds":51.00332},` +
		`{"feature":"one","odds":44},` +
		`{"feature":"a","odds":12.112},` +
		`{"feature":"b","odds":12.112},` +
		`{"feature":"four","odds":12.112},` +
		`{"feature":"two","odds":0}]`

	// map order is random, so run it several times.
	for range 20 {
		res, err := json.Marshal(odds)
		assert.Nil(err)
		assert.Equal(exp, string(res))
	}
}

func TestUnmarshal(t *testing.T) {
	assert := assert.New(t)
	jsn := `
[
  {"feature":"three","odds":51.00332},
  {"feature":"one","odds":44},
  {"feature":"four","odds":12.112},
  {"feature":"two","odds":0}
]`

	var res output.OddsDetails

	err := json.Unmarshal([]byte(jsn), &res)
	assert.Nil(err)
	assert.Equal(output.OddsDetails{
		"one":   44.0,
		"two":   0,
		"three": 51.00332,
		"four":  12.112,
	}, res)
}

func TestNew(t *testing.T) {
	assert := assert.New(t)
	fake := ft.Feature{Name: "priorOdds", Value: "true"}
	plain := ft.Feature{Name: "kind", Value: "plain"}
	odds := posterior.Odds{
		PriorOdds: map[ft.Class]float64{"Jar1": 1.5, "Jar2": 0.6},
		Likelihoods: posterior.Likelihoods{
			"Jar1": {plain: 2, fake: 3},
			"Jar2": {plain: 0.5, fake: 0.25},
		},
	}
	assert.Equal(output.OddsDetails{
		output.PriorOddsKey: 1.5,
		"kind: plain":       2,
		"priorOdds: true":   3,
	}, output.New(odds, "Jar1"))

	// prior odds were ignored.
	odds.PriorOdds = nil
	assert.Equal(output.OddsDetails{
		"kind: plain":     0.5,
		"priorOdds: true": 0.25,
	}, output.New(odds, "Jar2"))

	assert.Empty(output.New(odds, "Jar3"))
}
