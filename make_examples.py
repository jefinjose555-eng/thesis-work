"""Creates example_history.csv and example_plan.csv from the TAWOS files of the repository.
Run from the repository root:  py make_examples.py"""
import csv, os
D = os.environ.get('TAWOS_DIR', 'tawos_extracted')
hours = [r['timespent_hours'] for r in csv.DictReader(open(f'{D}/tawos_tasks_and_links.csv'))
         if r['timespent_hours'] not in ('', None) and float(r['timespent_hours']) > 0]
with open('example_history.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['hours']); w.writerows([[h] for h in hours])
tasks = [r['task_id'] for r in csv.DictReader(open(f'{D}/dag_pert_ready/tasks_pert.csv'))]
dep = {t: [] for t in tasks}
for e in csv.DictReader(open(f'{D}/dag_pert_ready/edges_dag.csv')):
    if e['source'] in dep and e['target'] in dep: dep[e['target']].append(e['source'])
with open('example_plan.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['task', 'depends_on']); w.writerows([[t, ';'.join(dep[t])] for t in tasks])
print('example_history.csv: %d finished tasks; example_plan.csv: %d tasks' % (len(hours), len(tasks)))
