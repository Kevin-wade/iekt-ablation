"""Invalid inputs must fail rather than silently fabricate/drop interactions."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pykt.preprocess.mathcd_preprocess import read_data_from_csv

class ValidationTests(unittest.TestCase):
    def run_case(self, change):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'Grade3';(root/'raw').mkdir(parents=True);(root/'mapping').mkdir()
            (root/'mapping/id_mapping.json').write_text(json.dumps(dict(students={'s_a':0},exercises={'e_a':0,'e_b':1},kcs={'k':0})))
            (root/'mapping/q_matrix.csv').write_text('exercise_id,kc_ids\n0,[0]\n1,[0]\n')
            rows=[dict(student_id='s_a',exercise_id='e_a',correct='1',timestamp='2020-01-01 00:00:00',interaction_order='0'),dict(student_id='s_a',exercise_id='e_b',correct='0',timestamp='2020-01-02 00:00:00',interaction_order='1')]
            change(rows)
            with (root/'raw/grade_3_data_en.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            with self.assertRaises((ValueError,KeyError)):
                read_data_from_csv(root,Path(tmp)/'data.txt')
            self.assertFalse((Path(tmp)/'data.txt').exists())
    def test_nonbinary(self):self.run_case(lambda r:r[0].update(correct='2'))
    def test_duplicate_order(self):self.run_case(lambda r:r[1].update(interaction_order='0'))
    def test_missing_mapping(self):self.run_case(lambda r:r[1].update(exercise_id='unknown'))
    def test_duplicate_pair(self):self.run_case(lambda r:r[1].update(exercise_id='e_a'))
    def test_time_contradiction(self):self.run_case(lambda r:r[1].update(timestamp='2019-01-01 00:00:00'))

if __name__=='__main__':unittest.main()
