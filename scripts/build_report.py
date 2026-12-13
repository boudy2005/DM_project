"""Compose the report page by page in HTML and print it to PDF with Microsoft Edge or Google Chrome.

The default is the public copy. Pass --team-file and --out for a private copy with student IDs.
"""
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import report_figures as charts
from publication import ROOT, options, info, df, a, b, early, mid, groups, fs, result_rows

folder, team = options()

blocks, counts = [], {'Figure': 0, 'Table': 0}


def row(main, caption_html=''):
    """A piece of the body. A table is titled above, a figure is captioned underneath."""
    if not caption_html:
        return main
    if '<b>Table ' in caption_html:
        return f'<div class="tbl">{caption_html}{main}</div>'
    return f'<div class="fig">{main}{caption_html}</div>'


def p(value):
    return f'<p>{value}</p>'


def section(number, name):
    return f'<h1 data-section>{number}. {name}</h1>'


def sub(title):
    return f'<h2>{title}</h2>'


def caption(kind, title, note=''):
    counts[kind] += 1
    note = f' <span>{note}</span>' if note else ''
    return f'<div class="cap"><b>{kind} {counts[kind]}.</b>{title}{"." + note if note else ""}</div>'


def table(rows, numeric=(), widths=(), marked=(), kind=''):
    cols = ''.join(f'<col style="width:{w}%">' for w in widths)
    cls = lambda j: ' class="r"' if j in numeric else ''
    head = ''.join(f'<th{cls(j)}>{v}</th>' for j, v in enumerate(rows[0]))
    body = ''
    for i, values in enumerate(rows[1:], 1):
        if isinstance(values, str):
            body += f'<tr class="group"><td colspan="{len(rows[0])}">{values}</td></tr>'
            continue
        mark = ' class="hl"' if i in marked else ''
        body += f'<tr{mark}>' + ''.join(f'<td{cls(j)}>{v}</td>' for j, v in enumerate(values)) + '</tr>'
    return f'<table class="{kind}"><colgroup>{cols}</colgroup><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def page(*items):
    """Add to the body in reading order; headings and paragraphs become blocks of their own."""
    for item in items:
        parts = re.findall(r'<(?:p|h1|h2)[ >].*?</(?:p|h1|h2)>', item, re.S)
        blocks.extend(parts if ''.join(parts) == item else [item])


def shares():
    rows = [['Category', 'Final grade', 'Records', 'Share of records']]
    for name, grade, count, share, colour in [('High', '0 to 9', '230', 22.0, charts.HIGH),
                                              ('Medium', '10 to 13', '520', 49.8, charts.MEDIUM),
                                              ('Low', '14 to 20', '294', 28.2, charts.LOW)]:
        bar = f'<span class="share" style="width:{share * 0.85:.1f}mm;background:{colour}"></span>{share:.1f}%'
        rows.append([name, grade, count, bar])
    return table(rows, numeric=(2,), widths=(16, 18, 14, 52))


# ------------------------------------------------------------- 1 and 2
page(section(1, 'Finding students at risk early'),
     row(p('We asked how well schools could identify students who may need support before final grades arrive. The early '
           'model uses information such as study habits, past failures and absences. The second model adds the period '
           'grades, G1 and G2. The absence total has no recorded cutoff, so the early result cannot establish what '
           'would be known on the first day of school.')
         + p('For each version we built one model that predicts the risk category and another that predicts the final '
             'grade. We also grouped students by behaviour with clustering, and put the models in a web application with '
             'a small question-answering assistant and a what-if tool.')
         + p('Figure 1 shows the path from the two data files to the models.')),
     row(charts.pipeline(), caption('Figure', 'From the two course files to the saved models')),
     section(2, 'The data and what we predict'),
     row(p('We used the Student Performance dataset from the UCI Machine Learning Repository (Cortez and Silva, 2008). '
           'It was collected in two secondary schools in Portugal in the 2005-06 school year, from school reports and '
           'questionnaires. There is one file for Mathematics with 395 records and one for Portuguese with 649. We joined '
           'them into 1,044 records and added a column called "subject". Each file has 33 columns: 30 attributes about '
           'the student and three grades. All grades run from 0 to 20.')
         + p('There are no missing values. The files do not contain a student number, so a student who takes both courses '
             'appears as two records that cannot be linked for certain. This matters for how we split the data (section 4). '
             'The attributes are listed in Table 2.')),
     row(sub('2.1 Target variables')
         + p('The numeric target is G3, the final grade. For classification we turned G3 into three risk categories. The '
             'pass mark in this grading system is 10, so anything below it is High risk. We split the passing grades at '
             '14 to separate students who pass comfortably from those closer to the line. We did not use thirds of the '
             'data, because the same grade would then mean different things in the two subjects.')))
page(row(shares(), caption('Table', 'Risk categories', 'Built from the final grade, G3.')))

GROUPS = [
    ('The student', [['sex', 'binary', 'F or M'], ['age', 'numeric', '15 to 22 years'],
                     ['health', 'ordinal', 'current health, 1 (very bad) to 5 (very good)']]),
    ('Home and family', [
        ['address', 'binary', 'urban or rural'], ['famsize', 'binary', 'family of up to 3, or more than 3'],
        ['Pstatus', 'binary', 'parents living together or apart'],
        ['Medu, Fedu', 'ordinal', 'education of mother and father, 0 (none) to 4 (higher)'],
        ['Mjob, Fjob', 'nominal', 'teacher, health, services, at home, other'],
        ['guardian', 'nominal', 'mother, father, other'], ['famrel', 'ordinal', 'quality of family relationships, 1 to 5'],
        ['internet, romantic', 'binary', 'internet at home, in a relationship']]),
    ('School and study', [
        ['school', 'binary', 'GP or MS'], ['reason', 'nominal', 'why this school: home, reputation, course, other'],
        ['traveltime', 'ordinal', '1 (under 15 minutes) to 4 (over 1 hour)'],
        ['studytime', 'ordinal', 'weekly study, 1 (under 2 hours) to 4 (over 10 hours)'],
        ['failures', 'numeric', 'number of past class failures'],
        ['schoolsup, famsup', 'binary', 'extra support from school, from family'],
        ['paid', 'binary', 'paid extra classes in the subject'],
        ['activities, nursery', 'binary', 'extra-curricular activities, attended nursery school'],
        ['higher', 'binary', 'wants to continue to higher education'],
        ['absences', 'numeric', 'number of school absences']]),
    ('Free time', [['freetime, goout', 'ordinal', 'free time and going out with friends, 1 to 5'],
                   ['Dalc, Walc', 'ordinal', 'alcohol use on workdays and weekends, 1 to 5']]),
    ('Grades', [['G1, G2', 'numeric', 'first and second period grades, 0 to 20'],
                ['G3', 'numeric', 'final grade, 0 to 20 (target)']]),
]
attribute_rows = [['Attribute', 'Type', 'Meaning and values']]
for name, items in GROUPS:
    attribute_rows += [name] + items





page(row(table(attribute_rows, widths=(23, 13, 64), kind='attributes'),
     caption('Table', 'Attributes in the dataset', 'Grouped here by theme. The type column says how each one is encoded.')))

# ------------------------------------------------------------- 3
page(section(3, 'What the data shows'),
     row(p('The mean final grade is 11.34 and 78.0% of records pass. Figure 2 shows two things worth noting. There is a '
           'separate block of zeros, 53 records in total, all with zero recorded absences. The dataset does not explain '
           'them, so we kept them as failures. The two subjects also differ: 32.9% of Mathematics records fail against '
           '15.4% in Portuguese.')),
     row(charts.grades(), caption('Figure', 'Final grade by subject', 'Red bars are failing grades. Both panels use the same scale.')),
     row(p('Past failures show the clearest pattern among the background attributes. The pass rate is 85.0% for students '
           'with no past failure, 51.7% with one, and 33.3% with two (Figure 3). Still, most students have never failed, '
           'so this column alone cannot find everyone who is at risk.')),
     row(charts.failures(), caption('Figure', 'Pass rate by number of past failures')))

page(row(p('Students who want to go on to higher education do better: 80.7% pass, compared with 48.3% of those who do '
           'not. The pass rate also rises with weekly study time, up to the 5 to 10 hour group (Figure 4).')),
     row(charts.study_and_plans(), caption('Figure', 'Pass rate by study time and by plans for higher education')),
     row(p('Absences are very skewed. Most students have only a few, while 54 records are above the usual outlier limit '
           'of 15 and the maximum is 75. We did not remove them since they are believable values. The pass rate falls for '
           'students with many absences, although those groups are small (Figure 5).')),
     row(charts.absences(), caption('Figure', 'Pass rate by number of absences')),
     row(p('The strongest relationships are between the grades themselves. Spearman correlation with G3 is 0.95 for G2 '
           'and 0.88 for G1, against -0.41 for past failures (Figure 6). This is why we kept the two versions of the '
           'problem apart. A model that has seen G2 is answering a much easier question.')))

page(row(charts.correlations(), caption('Figure', 'Spearman correlation of each numeric attribute with the final grade',
                                        'Sorted by strength. Red means the attribute goes with a lower grade.')),
     row(p('These are observed differences in one group of students. They do not tell us that changing an attribute would '
           'change the grade. For example, students who receive school support often do worse, most likely because '
           'support is given to those who are already struggling. Notebook 01 contains 13 figures with a note under each '
           'one.')))

# ------------------------------------------------------------- 4
page(section(4, 'Preparing the data'),
     row(sub('4.1 Splitting without leakage')
         + p('The same person can appear in both subjects, so a normal random split could put one of their records in '
             'training and the other in testing. The dataset authors join the two files on 13 demographic and family '
             'attributes. We turned those values into a profile key and found 662 distinct keys, 366 of them in both '
             'files. The authors\u2019 join returns 382 rows because some keys occur more than once within a file. A key '
             'is not a verified identity, so we do not know the number of real students. We used it as the group when '
             'splitting, which keeps identical profiles on one side.')
         + p('We held out 209 records for testing and used 5-fold grouped, stratified cross-validation on the other 835. '
             'Every preparation step sits inside a scikit-learn pipeline, so it is fitted on the training folds only: '
             'missing values are imputed (in case new data has any), text columns are one-hot encoded and numeric columns '
             'are standardised. G3, the key and the labels are never used as inputs.')),
     row(sub('4.2 Feature engineering and selection')
         + p('We added seven features: weekly alcohol use (workdays and weekends combined), the higher of the two '
             'parents\u2019 education levels, the number of support sources, a social activity score, the logarithm of '
             'absences, the ratio of study time to social activity, and a flag for any past failure. The model with grades '
             'also gets G1, G2, their mean and the change between them. We then compared ways of reducing the number of '
             'inputs for the model without grades (Table 3).')),
     row(table([['Variant', 'Inputs', 'Macro-F1', 'High-risk recall']] + [
         [{0: 'Original features only', 1: 'Original and new features', 2: 'Mutual information, top 10',
           3: 'Mutual information, top 20', 4: 'Recursive feature elimination, 15', 5: 'Extra Trees importance',
           6: 'PCA, 95% of variance', 7: 'PCA, 10 components'}[i], int(r.n_features), f'{r.macro_f1:.3f}',
          f'{r.high_risk_recall:.3f}'] for i, r in fs.iterrows()], numeric=(1, 2, 3), widths=(52, 12, 16, 20), marked=(2,)),
         caption('Table', 'Feature selection for gradient boosting without grades',
                 'Cross-validation. The highlighted row is the one we kept.')),
     row(p('Using all 51 encoded inputs gave the best score, so we kept them. The gap over the original 44 is small '
           'compared with the variation between folds, and we do not claim that the new features make a large difference.')))

# ------------------------------------------------------------- 5
tuned = {r['model']: (r, s) for r, s in zip(early['tuned_classifiers'], mid['tuned_classifiers'])}
cv_rows = [['Model', 'Macro-F1, default', 'Macro-F1, tuned', 'High-risk recall, tuned', 'With grades: macro-F1, tuned']]
for r in early['cv_classifiers']:
    pair = tuned.get(r['model'])
    cv_rows.append([r['model'], f"{r['macro_f1']:.3f}"] + (
        [f"{pair[0]['cv_macro_f1']:.3f}", f"{pair[0]['cv_high_risk_recall']:.3f}", f"{pair[1]['cv_macro_f1']:.3f}"]
        if pair else ['\u2013'] * 3))
chosen = tuple(i for i, r in enumerate(cv_rows) if r[0] == 'Gradient Boosting')

page(section(5, 'Models and results'),
     row(sub('5.1 Classification')
         + p('We compared logistic regression, a decision tree, a random forest, gradient boosting, a support vector '
             'machine and k-nearest neighbours with a baseline that always predicts the most common category. Four of '
             'them were then tuned with a grouped grid search. We ranked models by macro-F1, which gives the three '
             'categories equal weight. Accuracy alone is misleading here: the baseline is right about half the time but '
             'never finds a failing student. When two models were within 0.01 of each other, we chose the one with the '
             'higher recall on the High risk category.')),
     row(table(cv_rows, numeric=(1, 2, 3, 4), widths=(32, 14, 14, 18, 22), marked=chosen),
         caption('Table', 'Cross-validation results',
                 'The first three score columns are without grades. Highlighted: the model chosen for that version.')),
     row(p('Without grades, the support vector machine had the highest macro-F1 (0.566). Gradient boosting was very close '
           '(0.562) and found more of the failing students, 61.9% against 55.4%, so we chose it, with depth 3, learning '
           'rate 0.03 and 100 iterations. With grades, the random forest was best (600 trees, depth 10).')),
     row(sub('5.2 Predicting the final grade')
         + p('For the numeric grade we compared ridge regression, a random forest and gradient boosting with a baseline '
             'that always predicts the training mean. Cross-validated RMSE picked the random forest in both versions. We '
             'also report MAE because it can be read directly as marks out of 20.')))


def matrix(title, result):
    body = '<tr><th class="side"></th><th>High</th><th>Medium</th><th>Low</th></tr>'
    for i, (label, values) in enumerate(zip(['High', 'Medium', 'Low'], result['confusion_matrix'])):
        body += f'<tr><th class="side">{label}</th>'
        for j, value in enumerate(values):
            share = value / sum(values)
            ink = '#fff' if share > 0.45 else 'var(--ink)'
            miss = ' class="miss"' if i == 0 and j > 0 else ''
            body += (f'<td{miss} style="background:rgba(22,41,74,{0.04 + share * 0.86:.2f});color:{ink}">'
                     f'<b>{value}</b><small>{share:.0%}</small></td>')
        body += '</tr>'
    return f'<table class="matrix"><caption>{title}</caption>{body}</table>'


results = [['Setting', 'Macro-F1', 'High-risk recall', 'High-risk precision', 'PR-AUC', 'MAE', 'RMSE',
            'R\u00b2']] + result_rows()

page(row(sub('5.3 Results on the test set')
         + p('Table 5 gives the results on the 209 records that were never used for training or selection.')),
     row(table(results, numeric=(1, 2, 3, 4, 5, 6, 7), widths=(23, 11, 11, 12, 11, 10, 11, 11), marked=(2, 3)),
         caption('Table', 'Test set results', 'The first four scores judge the risk category, the last three the numeric '
                 'grade. PR-AUC is the average precision for High risk.')),
     row(p(f"Without grades the accuracy is {a['accuracy']:.1%} and the one-vs-rest ROC-AUC is {a['roc_auc_ovr']:.3f}. "
           f"With grades they rise to {b['accuracy']:.1%} and {b['roc_auc_ovr']:.3f}. The first model is clearly better "
           'than the baseline but it is weak, and we would not use it to make decisions about a student. The second is '
           'much stronger, although it can only be used after the second period. For High risk alone, PR-AUC is '
           f"{result_rows()[1][4]} without grades and {result_rows()[2][4]} with them, against {result_rows()[0][4]} "
           'for a random ranking.')),
     row(f'<div class="pair">{matrix("Without grades", a)}{matrix("With G1 and G2", b)}</div>',
         caption('Figure', 'Confusion matrices on the test set',
                 'Rows are the actual class, columns the prediction, with the share of each actual class. Red outline: '
                 'failing students the model missed.')),
     row(sub('5.4 Error analysis')
         + p('There are 46 failing records in the test set. The model without grades finds 25 and misses 21. Twenty of '
             'those 21 students had never failed before, which suggests the model leans heavily on failure history. It '
             'also flags 29 students who actually passed. With grades it finds 40, misses 6 and raises 14 false alarms.')))

page(row(p('We also tried flagging a student whenever the High risk probability reaches 0.30. This found 30 failing '
           'students instead of 25, but false alarms went from 29 to 42 and precision dropped from 46% to 42%. Since we '
           'tried this after seeing the test set, we treat it as exploratory and kept the default rule in the application.')),
     row(table([['Rule, model without grades', 'Failing students found', 'False alarms', 'Precision'],
                ['Most likely class (used in the app)', '25 of 46', '29', '46%'],
                ['Flag when P(High) is 0.30 or more', '30 of 46', '42', '42%']],
               numeric=(1, 2, 3), widths=(46, 24, 16, 14)),
         caption('Table', 'Two decision rules for the model without grades')),
     row(sub('5.5 Important features')
         + p('We shuffled one column at a time on the test set and measured how much macro-F1 dropped. Without grades, '
             'past failures matter most, with a drop of 0.054 (Figure 8). School, sex and mother\u2019s education follow '
             'with much smaller values and wide error bars, so their order should not be read too closely. With grades, '
             'shuffling G2 lowers macro-F1 by 0.411 and everything else is far behind.')),
     row(charts.importance(), caption('Figure', 'Permutation importance for the model without grades', 'The eight largest.')))

# ------------------------------------------------------------- 6
labels = list(groups['name'])  # the same names the application shows
group_rows = [['Group', 'Records', 'Mean G3', 'High risk']] + [
    [label, int(r['size']), f'{r.mean_G3:.2f}', f'{r.high_risk_rate:.1%}']
    for label, (_, r) in zip(labels, groups.iterrows())]


def profile():
    columns = {'higher': 'Higher ed. plans', 'failures': 'Past failures', 'studytime': 'Study time',
               'absences': 'Absences', 'goout': 'Going out', 'Walc': 'Weekend alcohol', 'Dalc': 'Workday alcohol',
               'schoolsup': 'School support'}
    data = df[list(columns)].copy()
    for name in ('higher', 'schoolsup'):
        data[name] = (data[name] == 'yes').astype(int)
    z = (groups[list(columns)] - data.mean()) / data.std()
    head = '<tr><th>Group</th>' + ''.join(f'<th>{v}</th>' for v in columns.values()) + '</tr>'
    body = ''
    for i, label in enumerate(labels):
        body += f'<tr><td>{label}</td>'
        for name in columns:
            value = groups[name].iloc[i]
            strength = min(abs(z[name].iloc[i]) / 2.5, 1)
            ink = '#fff' if strength > 0.55 else 'var(--ink)'
            shown = f'{value:.0%}' if name in ('higher', 'schoolsup') else f'{value:.1f}'
            body += f'<td style="background:rgba(22,41,74,{strength * 0.85:.2f});color:{ink}">{shown}</td>'
        body += '</tr>'
    return f'<table class="heat"><colgroup><col style="width:23%"></colgroup><thead>{head}</thead><tbody>{body}</tbody></table>'


page(section(6, 'Student groups'),
     row(p('For clustering we used 17 attributes about behaviour and support, standardised, over all records. Grades, sex, '
           'age and the risk labels were left out, so the groups could not simply copy the outcome. We tried K-Means for k '
           'from 2 to 10. The silhouette was highest at k = 4 (0.124), only slightly above k = 2, and Ward clustering with '
           'four groups agreed reasonably well with it (adjusted Rand index 0.675). After forming the groups we looked at '
           'their grades.')),
     row(table(group_rows, numeric=(1, 2, 3), widths=(52, 16, 16, 16), marked=(1,)),
         caption('Table', 'The four groups', 'Grades were looked at only after the groups were formed.')),
     row(profile(), caption('Figure', 'Average value of some attributes in each group',
                            'Stronger colour means further from the overall average.')),
     row(p('The first group has no plans for higher education and more past failures, and half of its records are high '
           'risk. The silhouette value is low, which means the groups overlap a lot. They are useful for describing '
           'habits, but they should not be used to label a particular student. The clusters are not used by the '
           'prediction models.')))

# ------------------------------------------------------------- 7
shot = base64.b64encode((ROOT / 'reports/figures/student_lens.png').read_bytes()).decode()

page(section(7, 'The Student Lens application'),
     row(p('The application, called Student Lens, is built with Streamlit and uses the saved models directly. It can '
           'score a single student or a CSV file, explain a prediction, show the clusters and the model results, run '
           'what-if scenarios and answer questions. For a CSV file it checks the columns and reports invalid rows before '
           'scoring.')),
     row(f'<img class="shot" src="data:image/png;base64,{shot}">', caption('Figure', 'Home page of the application')),
     row(p('Test record 7 is a good example of how the two versions can disagree. Without grades the prediction is High '
           'risk with a grade of 10.6. After entering G1 = 10 and G2 = 12 it becomes Medium with a grade of 11.9. The '
           'actual final grade was 11. The category is now correct, while the grade estimate is slightly further from the '
           'truth. The two are produced by separate models, so this can happen.')))

page(row(sub('7.1 The assistant')
         + p('The assistant answers questions using functions that read the data and the saved results, and shows the '
             'evidence it used. It works without an internet connection, and can optionally use the Claude API if a key is '
             'provided. When it does not understand a condition in a question, it says so and gives no number. We checked '
             '21 facts from nine test questions against the raw data and saved results, and all of them matched.')),
     row(table([['Question', 'Answer'],
                ['How many students are high risk?', '230 of 1,044 records (22%).'],
                ['How many students with exactly two past failures are high risk?', '22 of the 33 matching records.'],
                ['Which model performed best?',
                 'Gradient boosting without grades (macro-F1 0.533), random forest with grades (0.842).']], widths=(48, 52)),
         caption('Table', 'Example questions and answers')),
     row(sub('7.2 What-if scenarios')),
     row(table([['Scenario', 'High risk, before and after', 'Predicted grade, before and after'],
                ['A: better attendance, more study, plans higher education', '60.8% \u2192 53.6%', '8.2 \u2192 8.5'],
                ['C: more support and tutoring', '39.4% \u2192 39.1%', '9.0 \u2192 9.0'],
                ['E: G2 falls from 12 to 7', '0.1% \u2192 55.1%', '13.0 \u2192 7.7']],
               numeric=(1, 2), widths=(48, 26, 26)), caption('Table', 'Three scenarios from the application')),
     row(p('Scenario A keeps the two past failures, which limits how far the risk can fall. Scenario C hardly moves. '
           'Scenario E shows how much the model with grades depends on G2. These results show how the model reacts when '
           'its inputs change. They are not estimates of what tutoring or better attendance would actually achieve.')))


# ------------------------------------------------------------- 8
findings = [['Finding', 'What we saw and what a school could try'],
    ['1. One failed class is a warning sign.',
     'The pass rate falls from 85% to 52% after a single past failure. A school could offer these students a short '
     'planning meeting at the start of the year.'],
    ['2. A third of Mathematics records fail, about twice the share in Portuguese.',
     'Extra sessions could be tried with one class and compared with another.'],
    ['3. Outreach should not be limited to students with a history.',
     'Twenty of the 21 failing students that the first model missed had never failed, and an open invitation to a '
     'progress review would reach them.'],
    ['4. The second period grade is worth waiting for.',
     'Missed failing students drop from 21 to 6 once G1 and G2 are known, so a second round of checks after G2 '
     'makes sense.'],
    ['5. Plans for further study are linked to results.',
     '48% of students with no such plans pass, against 81% of the others. A conversation about goals, including '
     'vocational routes, could help.']]

page(section(8, 'What a school could try'),
     row(table(findings, widths=(34, 66)), caption('Table', 'Findings and what to try')),
     row(p('Any of these should be tried on a small scale first. The predictions are meant to start a conversation with a '
           'student, and a teacher should review each case before anyone is contacted.')))

# ------------------------------------------------------------- 9 and 10
limits = [
    ('Small, old sample', 'The data is small and old. It covers two schools in one country in 2005-06, so the results may '
                          'not hold elsewhere.'),
    ('Undated absences', 'Absences have no date. The total may include days missed after the moment we want to make a '
                         'prediction, which would make the model without grades look better than it really is.'),
    ('Uncalibrated scores', 'The probabilities are not calibrated. A score of 0.30 should not be read as a 30% chance of '
                            'failing.'),
    ('Approximate matching', 'Students are matched by 13 attributes, not by a real identifier, and most answers in the '
                             'questionnaires are self-reported.'),
]
page(section(9, 'Limitations and future work'),
     row(sub('9.1 Limitations')),
     '<ul>' + ''.join(f'<li><b>{title}.</b> {body}</li>' for title, body in limits) + '</ul>',
     row(sub('9.2 Planned improvements')),
     row(table([['Improvement', 'Why it is needed', 'How we would do it', 'How we would measure it'],
                ['Calibrate the probabilities and choose a threshold',
                 'The model without grades misses 21 of 46 failing students.',
                 'Fit a calibrator on grouped out-of-fold scores, then pick the threshold from the cost of a miss and of a '
                 'false alarm.', 'Brier score, recall and precision on new data.'],
                ['Use attendance up to a fixed date', 'The current total may use future information.',
                 'First repeat cross-validation without absences. Then collect only the first four weeks of attendance.',
                 'Change in macro-F1 and High-risk recall.'],
                ['Test on other schools and years', 'Two schools cannot show that the model transfers.',
                 'Train on one school and test on the other, then test on a later year.',
                 'Drop in macro-F1, and recall by sex and address with group sizes.']], widths=(22, 22, 34, 22)),
         caption('Table', 'Improvements')),
     row(p('We would also keep personal data to a minimum, limit access to authorised staff and give students a way to '
           'question a flag before this was used in a real school.')))

references = [
    'P. Cortez and A. Silva (2008). Using data mining to predict secondary school student performance. Proceedings of 5th '
    'Future Business Technology Conference, Porto, <span class=nowrap>pp. 5-12</span>.',
    'P. Cortez (2014). Student Performance [dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T '
    '(CC BY 4.0).',
    'F. Pedregosa et al. (2011). Scikit-learn: machine learning in Python. Journal of Machine Learning Research, 12, '
    'pp. 2825-2830.',
    'Streamlit documentation. https://docs.streamlit.io',
]
page('<div class="report-close">'
     + sub('Conclusion')
     + p('The model without grades caught 25 of 46 failures. With G1 and G2 it caught 40. Use the early flag '
         'to offer support, and validate both models on newer records from other schools.')
     + sub('References')
     + '<div class="refs">' + ''.join(f'<p><b>[{n}]</b>{r}</p>' for n, r in enumerate(references, 1))
     + '</div></div>')


# ------------------------------------------------------------- title band and abstract
def masthead():
    names = ''.join(f'<div><b>{m["name"]}</b> <span>{m.get("id", "")}</span></div>' for m in team)
    short = lambda url: url.replace('https://', '')
    course = info['course']
    instructor = '' if info['instructor'].startswith('[') else f"<br>Instructor: {info['instructor']}"
    return f'''<div class="masthead">
<div class="course"><span>{course['code']} {course['name']}</span><span>{course['semester']} &nbsp;/&nbsp; Topic 3</span></div>
<div class="title">Student Lens</div>
<div class="subtitle">Student Academic Performance and Risk Analysis</div>
<div class="university">{course['university']}, {course['faculty']}{instructor}</div>
<div class="finding">
<div class="finding-title">Failing records caught on the same test set</div>
<dl><dt>{a['confusion_matrix'][0][0]} of {sum(a['confusion_matrix'][0])}</dt><dd>Without period grades</dd></dl>
<dl><dt>{b['confusion_matrix'][0][0]} of {sum(b['confusion_matrix'][0])}</dt><dd>With G1 and G2</dd></dl>
</div>
<div class="team">{names}</div>
<div class="links"><b>Code</b><span><a href="{info['repo_url']}">{short(info['repo_url'])}</a></span><b>Web application</b><span><a href="{info['deployment_url']}">{short(info['deployment_url'])}</a></span></div>
</div>'''


ABSTRACT = (
    'We analysed 1,044 Mathematics and Portuguese course records from two Portuguese schools. About 22% ended below '
    'the pass mark of 10 out of 20. We compared risk classification and grade prediction with and without first- '
    'and second-period grades. In a test of 209 held-out records, the model without grades caught 25 of 46 failures '
    'and the model with grades caught 40. The stronger result is available only after both grades are released. '
    'The application also shows four overlapping behaviour groups, lets users compare what-if scenarios, and '
    'answers questions with evidence from the data. The early result supports a check-in with a teacher. '
    'Use in another school would require fresh validation.')


def block(html):
    """Mark what the page script needs to know about a block."""
    if html.startswith('<h1'):
        return f'<div data-section data-keep>{html}</div>'
    flags = ' data-float' if html.startswith(('<div class="fig"', '<div class="tbl"')) else ''
    flags += ' data-keep' if html.startswith(('<h2', '<p class="last"')) else ''
    return f'<div{flags}>{html}</div>'


def document():
    opening = [masthead(), f'<div class="abstract" data-keep><h2>Abstract</h2>{p(ABSTRACT)}</div>']
    flow = ('<div id="flow" data-short="Student Lens" data-long="Student Academic Performance and Risk Analysis" '
            'data-course="AIE323 Course Project">' + opening[0] + opening[1]
            + ''.join(block(html) for html in blocks) + '</div>')
    css = (ROOT / 'scripts/report.css').read_text(encoding='utf8')
    script = (ROOT / 'scripts/paginate.js').read_text(encoding='utf8')
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<title>Student Academic Performance and Risk Analysis</title><style>{css}</style></head>'
            f'<body>{flow}<script>{script}</script></body></html>')


def browser():
    spots = [os.environ.get('REPORT_BROWSER'), shutil.which('msedge'), shutil.which('google-chrome'),
             shutil.which('chromium'), r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
             r'C:\Program Files\Google\Chrome\Application\chrome.exe',
             '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome']
    found = next((s for s in spots if s and Path(s).exists()), None)
    if not found:
        raise SystemExit('Install Microsoft Edge or Google Chrome, or set REPORT_BROWSER to its path.')
    return found


html = document()
pdf = folder / 'Project_Report.pdf'
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    source = Path(tmp) / 'report.html'
    source.write_text(html, encoding='utf8')
    command = [browser(), '--headless', '--disable-gpu', f'--user-data-dir={tmp}/profile', '--virtual-time-budget=4000']
    dom = subprocess.run(command + ['--dump-dom', source.as_uri()], capture_output=True, encoding='utf8', errors='ignore',
                         timeout=180, check=True).stdout
    found = re.search(r'data-fit="([^"]+)"', dom)
    fit = json.loads(found.group(1)) if found else []
    subprocess.run(command + ['--no-pdf-header-footer', f'--print-to-pdf={pdf}', source.as_uri()], capture_output=True,
                   timeout=180, check=True)
if os.environ.get('REPORT_DEBUG'):
    print('free mm / overflow mm per page:', list(enumerate(fit, 1)))
bad = [(n, free, over) for n, (free, over) in enumerate(fit, 1) if free < 0 or over > 0]
if bad or not fit:
    print('Layout problem (page, free mm, sideways overflow mm):', bad or 'could not measure')
print(pdf, len(fit), 'pages')
