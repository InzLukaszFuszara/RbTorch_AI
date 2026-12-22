Feature: Basic tutorials
  The reader copies code from the site, runs it with the installed gem and gets the same results.

  Scenario Outline: <tutorial>
    Given I open the tutorial site in English
    When I choose the tutorial "<tutorial>" from the list
    And I add the code of each step to a file and run it, getting the output shown on the page every time
    And I add the solution of the exercise
    Then the program finally prints "<result>"

    Examples:
      | tutorial                           | result                                        |
      | Your first tensor                  | :int64 10                                     |
      | Creating tensors                   | 2 4 6 8 10 [ CPULongType{5} ]                 |
      | Data types                         | 3                                             |
      | Tensor shape                       | [4, 6]                                        |
      | Selecting elements                 | 21 31 [ CPULongType{2} ]                      |
      | Arithmetic and broadcasting        | 32 68 212 [ CPUFloatType{3} ]                 |
      | Sums, means and maxima             | 2                                             |
      | Matrix multiplication              | 1 0 [ CPULongType{2} ]                        |
      | Comparisons and masks              | 28.0                                          |
      | Joining and splitting              | 0  1  2 3  4  5 [ CPULongType{2,3} ]          |
      | Views, copies and in-place changes | 1  0  1 1  0  1 1  0  1 [ CPUFloatType{3,3} ] |
      | Random numbers                     | true                                          |
      | Between tensors and Ruby           | 5.1 x 3.5 4.9 x 3.0 6.2 x 2.9                 |
      | Your first gradient                | 14.0                                          |
      | Gradient descent step by step      | -2.0                                          |
      | Linear regression                  | true                                          |
      | Layers and a network               | 337                                           |
      | Loss functions                     | 2.303 2.303                                   |
      | Your first classifier              | true                                          |
      | Saving and loading                 | true                                          |
