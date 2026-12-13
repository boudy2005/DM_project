# Student Lens demo

The four-minute recording uses the local build, the deterministic assistant and the held-out test split. The video shows the application only, with no sound or captions; the text below is for a live walkthrough. For a live run, apply the profile before predicting, then select the same mode on the batch page.

## 00:00  Student Lens

Can we spot a student who might need support before seeing their grades? Student Lens explores that question using just over a thousand course records from two Portuguese schools. These estimates are a starting point for a conversation. They are never a verdict on a student.

## 00:15  Risk categories

A final grade below ten is high risk. Ten through thirteen is medium, and fourteen or above is low. Two hundred and thirty records fell below the pass mark. The chart on the right separates the two subjects.

## 00:27  Past performance

Let’s look at past failures. The median final grade falls as the number of previous failures rises. The pass rate drops from eighty five percent with no previous failures to about fifty two percent after one. That association suggests who might benefit from an early check in.

## 00:44  One student

On the prediction page, we load record seven from the held out test set. We start without grades. This model still uses absences, so its performance on the very first day of school is unknown.

## 00:56  First prediction

The first model predicts high risk and a grade of ten point six. These are separate models. The classifier chooses a risk category, while the regressor estimates a numerical grade. The explanation compares each input with a typical training value.

## 01:11  After two terms

Now we switch to the second model. The same record has period grades of ten and twelve. The actual final grade, eleven, stays out of both models.

## 01:21  A useful disagreement

The prediction moves to medium risk and eleven point nine. The risk category is now correct. The numerical error actually grew on this example. A better model on average can still do worse for an individual.

## 01:33  Testing the full class

For a broader comparison, the batch page scores all two hundred and nine held-out test records, which the models never saw. With both period grades, accuracy is eighty four point two percent. The average absolute grade error is less than one point.

## 01:46  Evaluation

We compared six classifiers and a baseline using grouped cross validation. Matching profile keys stay together across folds. Without grades, gradient boosting catches twenty five of forty six failing records. With grades, a random forest catches forty.

## 02:02  Behaviour groups

We also clustered seventeen behaviour features without using grades. Four groups emerged. The high risk share ranges from about fifteen to fifty two percent. The low silhouette score tells us that these groups overlap.

## 02:16  Scenario A

In the first simulation, we change attendance, study time, and plans for higher education together. The estimated risk falls from about sixty one to fifty four percent. The profile still has two previous failures.

## 02:29  Scenario C

Next, we add school support, tutoring and more study time. Estimated risk stays close to thirty nine percent. This does not tell us whether tutoring works. Students who already struggle may receive more help.

## 02:42  Scenario E

For the third scenario, we switch to the model with grades. The second grade drops from twelve to seven. Risk moves from medium to high. The estimated final grade falls from thirteen to seven point seven.

## 02:54  Question one

The assistant uses tools that read the project data. Our first question asks how many records are high risk. We get two hundred and thirty, exactly the count on the dashboard.

## 03:05  Question two

Now we ask about exactly two previous failures. Of thirty three matching records, twenty two are high risk. The evidence shows the exact filter. That distinction matters because counting any previous failure would give a different answer.

## 03:20  Question three

Which model performed best? The assistant reads the saved evaluation. Macro F one rises from zero point five three three without grades to zero point eight four two with grades.

## 03:31  Verification

The verification panel compares twenty one facts across nine questions with the raw data and saved results. All twenty one checks pass. They cover these examples, so we still inspect the evidence for new questions.

## 03:45  Limits and next steps

The sample is small and comes from only two schools. Our next test would use a later cohort, with attendance measured at a fixed date. We would track missed failures and false alarms together before using the tool to guide support.

The live demonstration uses no API key.
