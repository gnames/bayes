package bayes

import (
	"slices"

	ft "github.com/gnames/bayes/ent/feature"
)

// Train collects counts of classes and features from the training data.
// Every element of the given slice is a training case that contains its
// class and a list of its features.
func (nb *bayes) Train(lfs []ft.ClassFeatures) {
	for i := range lfs {
		nb.classCases[lfs[i].Class]++
		nb.trainFeatures(lfs[i])
	}

	nb.classes = make([]ft.Class, len(nb.classCases))
	nb.casesTotal = 0
	var count int
	for k, v := range nb.classCases {
		nb.classes[count] = k
		nb.casesTotal += v
		count++
	}
	slices.Sort(nb.classes)
	nb.featTotal()
}

// trainFeatures increments the counts of features of a single training case
// for its class. A feature given more than once in the case is counted once.
func (nb *bayes) trainFeatures(lf ft.ClassFeatures) {
	seen := make(map[ft.Feature]struct{}, len(lf.Features))
	for _, v := range lf.Features {
		if _, ok := seen[v]; ok {
			continue
		}
		seen[v] = struct{}{}
		if _, ok := nb.featureCases[v]; !ok {
			nb.featureCases[v] = make(map[ft.Class]int)
		}
		nb.featureCases[v][lf.Class]++
	}
}
