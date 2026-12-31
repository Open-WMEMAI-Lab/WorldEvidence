import unittest
from worldevidence.physical_cohort_design import split_clusters, validate_split


class CohortTests(unittest.TestCase):
    def test_large_cohort(self):
        m={f"e{i}-{j}":f"c{i}" for i in range(1149) for j in range(2)}
        s=split_clusters(m,1137)
        self.assertEqual([len(s[k]) for k in s],[8,4,1137])
        ids=sum(s.values(),[])
        self.assertEqual(len({m[e] for e in ids}),1149)
        self.assertEqual(s,split_clusters(dict(reversed(list(m.items()))),1137))
        self.assertEqual(s,validate_split(ids,m,s,1137))

    def test_pseudoreplication(self):
        with self.assertRaises(ValueError):
            split_clusters({f"episode{i}":"same-session" for i in range(2000)},722)

    def test_changed_split(self):
        m={str(i):str(i) for i in range(20)}
        s=split_clusters(m,8)
        ids=sum(s.values(),[])
        with self.assertRaises(ValueError):validate_split(ids[:-1],m,s,8)
        s["test"][0]=s["donor"][0]
        with self.assertRaises(ValueError):validate_split(ids,m,s,8)

    def test_invalid(self):
        for m in ({},{"a":""},{"a":None}):
            with self.assertRaises(ValueError):split_clusters(m,1)
        with self.assertRaises(ValueError):split_clusters({"a":"b"},True)


if __name__ == "__main__":unittest.main()
