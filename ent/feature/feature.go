// Package feature provides types for classes and features used by the
// Bayes classifier for training and classification.
package feature

// ClassFeatures is a single training case. It contains a known class and
// features of an entity that belongs to that class.
type ClassFeatures struct {
	// Class is the known class of the training case.
	Class

	// Features are the features of the training case.
	Features []Feature
}

// Feature is an evidence used for classification. It consists of a name
// and a value, for example the name 'canFly' with the value 'false'.
type Feature struct {
	// Name is the name of the feature.
	Name

	// Value is the value of the feature.
	Value
}

// Class is a category (hypothesis) to which entities can be assigned.
type Class string

// Name is the name of a feature.
type Name string

// Value is the value of a feature.
type Value string
