import unittest
from scripts.tools.parallel_source_study import shard_for


class ParallelSourceStudyTest(unittest.TestCase):
    def test_pool_interleaves_all_trackers_and_covers_each_shard_once(self):
        from scripts.tools.launch_source_pool import plan_shards
        trackers=['tracker_'+str(i) for i in range(6)]
        plan=plan_shards(trackers)
        self.assertEqual(len(plan),144)
        self.assertEqual(len(set(plan)),144)
        self.assertEqual([t for t,_ in plan[:24]],trackers*4)
        self.assertEqual({s for _,s in plan},set(range(24)))

    def test_all_jobs_have_exactly_one_owner(self):
        jobs=[(source,"asset_"+str(i),seed) for source in ("rl","motion","generate")
              for i in range(100) for seed in (11,23,37,53,71)]
        owned=[{job for job in jobs if shard_for(*job,12)==shard} for shard in range(12)]
        self.assertEqual(set.union(*owned),set(jobs))
        self.assertEqual(sum(map(len,owned)),len(jobs))
        self.assertTrue(all(owned))

    def test_assignment_is_independent_of_iteration_order(self):
        jobs=[("motion",str(i),11) for i in range(20)]
        a={j:shard_for(*j,12) for j in jobs}
        b={j:shard_for(*j,12) for j in reversed(jobs)}
        self.assertEqual(a,b)


if __name__=="__main__":unittest.main()
