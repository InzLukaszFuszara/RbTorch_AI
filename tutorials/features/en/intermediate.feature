Feature: Intermediate tutorials
  The reader copies code from the site, runs it with the installed gem and gets the same results.

  Scenario Outline: <tutorial>
    Given I open the tutorial site in English
    When I choose the tutorial "<tutorial>" from the list
    And I add the code of each step to a file and run it, getting the output shown on the page every time
    And I add the solution of the exercise
    Then the program finally prints "<result>"

    Examples:
      | tutorial                            | result                               |
      | Custom dataset and batches          | 2                                    |
      | A custom model in a Ruby class      | linear.bias linear.weight scale true |
      | A convolutional network for images  | [100, 2]                             |
      | Overfitting and how to limit it     | true                                 |
      | Controlling the learning rate       | [0.05, 0.05]                         |
      | Resuming training                   | best 0.25                            |
      | Forecasting a time series           | [30, 10, 16] [1, 30, 16]             |
      | Working with Numo                   | :float64 2.0                         |
      | From a Polars table to a prediction | 5                                    |
      | Text classification                 | true                                 |
