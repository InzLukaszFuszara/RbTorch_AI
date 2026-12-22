Feature: Expert tutorials
  The reader copies code from the site, runs it with the installed gem and gets the same results.

  Scenario Outline: <tutorial>
    Given I open the tutorial site in English
    When I choose the tutorial "<tutorial>" from the list
    And I add the code of each step to a file and run it, getting the output shown on the page every time
    And I add the solution of the exercise
    Then the program finally prints "<result>"

    Examples:
      | tutorial                               | result                                    |
      | A custom differentiable function       | 0.1000 1.0000 [ CPUFloatType{2} ]         |
      | A custom operator in LibTorch          | -1.0000 0.5000 1.0000 [ CPUFloatType{3} ] |
      | TorchScript: a model without Ruby code | 2                                         |
      | A transformer from scratch             | true false                                |
      | Second-order optimization              | 3 -2 [ CPUDoubleType{2} ]                 |
