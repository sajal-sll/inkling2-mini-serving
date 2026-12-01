import unittest


class InteriorTileConditions(unittest.TestCase):
    def test_fast_path_implies_all_keys_visible(self):
        # Exercise boundary geometry independently of the generated GPU code.
        for window in [0,1,16,127,1024]:
            for block_n in [32,64,128]:
                for lo,hi in [(0,20),(63,83),(127,148),(2040,2061),(32750,32770)]:
                    for start in range(max(0,lo-1100)//block_n*block_n,hi+block_n,block_n):
                        fast=start+block_n<=lo+1 and (window==0 or start>=hi-window+1)
                        if fast:
                            self.assertLessEqual(start+block_n-1,lo)
                            if window:self.assertLess(hi-start,window)

    def test_skipped_bias_is_outside_extent(self):
        extent=1024
        for lo,hi in [(0,20),(1024,1045),(32750,32770)]:
            for last_key in [0,63,1023,lo-extent,lo-extent+1,lo]:
                if lo-last_key>=extent:
                    for pos in [lo,hi]:
                        self.assertGreaterEqual(pos-last_key,extent)


if __name__=='__main__':unittest.main()
