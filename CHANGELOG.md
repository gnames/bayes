# Changelog

## Unreleased

- Breaking: `Train` returns an error. It refuses a case with an empty class
  and leaves the classifier unchanged. `Load` refuses an empty class too.
  Calls that ignore the result still compile, but other implementations of
  the `Trainer` interface have to change.
- Change: clearer errors from `PosteriorOdds`: "need at least 2 trained
  classes, have N" instead of "classes are empty", "there are no cases" when
  `OptPriorOdds` counts are all zero, "no cases for trained class" when
  `OptPriorOdds` misses a trained class, and "infinite odds: all cases
  belong to class" instead of "infinite prior odds".
- Fix: with `OptIgnorePriorOdds(true)`, prior odds are not calculated, so
  `OptPriorOdds` values cannot cause an error.
- Change: `Likelihood` error for an unknown class is `unknown class '...'`
  instead of `there is no label '...'`, as in `PriorOdds`.
- Fix: `OddsDetails` JSON is always in the same order; features with the
  same odds are sorted by name.
- Remove the unimplemented `Odds` method, which always returned zero.
- Fix: `Load` returns an error for an inconsistent dump (no classes, a
  class listed twice, classes and class cases that do not match, a class
  without cases, a wrong `casesTotal`, feature cases of an unknown class or
  negative feature cases) and leaves the classifier unchanged. Before, such
  a dump could load and give empty or wrong results without an error.
- Fix: `PosteriorOdds` returns an error if `OptPriorOdds` has negative
  counts. Before, it calculated negative odds.
- Fix: `Likelihood` returns an error if there are no cases of other classes.
  Before, it returned zero.
- Breaking: prior odds are no longer kept in `posterior.Odds.Likelihoods`
  as a `priorOdds: true` feature, where a real feature with that name and
  value would overwrite them. They are in the new `posterior.Odds.PriorOdds`
  field. `output.New` keeps them under the key `priorOdds`
  (`output.PriorOddsKey`) instead of `priorOdds: true`.
- Fix: a feature repeated in a training case or in `PosteriorOdds` input is
  used once. Before, its likelihood was multiplied in for every copy.
- Fix: `MaxClass` is deterministic. Classes are sorted, a tie goes to the
  first class in alphabetical order, and `MaxClass` is set even if all odds
  are zero.
- Breaking: `Load` replaces the data of the classifier instead of merging
  with it.
- Fix: training more than once or loading into a classifier that already
  had data counted cases twice.
- Fix: `posterior.Odds.ClassCases` is a copy, changing it does not change
  the classifier.
- Fix: `OddsDetails.UnmarshalJSON` lost the decoded data.
- Fix: `PosteriorOdds` is safe for concurrent use. Options of a call were
  kept in the classifier, so parallel calls with different prior odds got
  each other's odds.

## [v0.5.2] - 2024-12-02 Mon

- Add CITATION.cff file.

## [v0.5.1]

- Add modules update.

## [v0.5.0]

- Add [#17]: JSON marshalling for OddsDetails output.

## [v0.4.0]

- Add: Refactor for better clarity, simplify data structures
  (backward incompatible).

## [v0.3.0]

- Add: Likelihood method to calculate a likelihood for a feature and a label
  (backward incompatible).

## [v0.2.1]

- Add: JSON instructions to posterior.Odds output.

## [v0.2.0]

- Add [#16]: improve architecture and usage
  (backward incompatible).

## [v0.1.3]

- Add: remove dependency on ginkgo testing.

## [v0.1.2]

- Add: rename priorOdds field.

## [v0.1.1]

- Add [#15]: golang module support.
- Fix: bug in odds calculation.

## [v0.1.0]

- Add [#14]: optionally exclude prior odds from calculation
- Add [#13]: labels are now their own type, not a string
- Add [#11]: override of prior odds by a client data
- Add [#10]: support of non-boolean features
- Add [#9]: continuous integration with Travis
- Add [#8]: implement dump/restore for trained data
- Add [#7]: references to other implementation of this algorithm
- Add [#6]: dynamic prior probability
- Add [#5]: Lidstone smoothing algorithm
- Add [#4]: Laplas smoothing algorithm
- Add [#3]: classifier for multiple hypotheses
- Add [#2]: classifier between two hypotheses
- Add [#1]: training for Bayes algorithm

## Footnotes

This document follows [changelog guidelines]

[v0.1.3]: https://github.com/gnames/bayes/compare/v0.1.2...v0.1.3
[v0.1.2]: https://github.com/gnames/bayes/compare/v0.1.1...v0.1.2
[v0.1.1]: https://github.com/gnames/bayes/compare/v0.1.0...v0.1.1
[v0.1.0]: https://github.com/gnames/bayes/tree/v0.1.0
[#15]: https://github.com/gnames/bayes/issues/15
[#14]: https://github.com/gnames/bayes/issues/14
[#13]: https://github.com/gnames/bayes/issues/13
[#11]: https://github.com/gnames/bayes/issues/11
[#10]: https://github.com/gnames/bayes/issues/10
[#9]: https://github.com/gnames/bayes/issues/9
[#8]: https://github.com/gnames/bayes/issues/8
[#7]: https://github.com/gnames/bayes/issues/7
[#6]: https://github.com/gnames/bayes/issues/6
[#5]: https://github.com/gnames/bayes/issues/5
[#4]: https://github.com/gnames/bayes/issues/4
[#3]: https://github.com/gnames/bayes/issues/3
[#2]: https://github.com/gnames/bayes/issues/2
[#1]: https://github.com/gnames/bayes/issues/1
