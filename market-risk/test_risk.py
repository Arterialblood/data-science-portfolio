import unittest
from barrier import *
from rates import *
from equity import forecast, rolling


class RiskTests(unittest.TestCase):
    def test_reflection(self):
        for s in [90,100,110,119]:
            mc, se = bridge(s,.2)
            self.assertLess(abs(mc-continuous(s,.2)),4*se)
            self.assertLess(continuous(s,.2),terminal(s,.2))

    def test_knockout(self):
        self.assertEqual(continuous(120,.2),0)
        self.assertGreater(terminal(120,.2),0)

    def test_vega(self):
        self.assertLess(greeks(continuous,100)[3],0)
        self.assertGreater(greeks(terminal,100)[3],0)
        for f in [terminal,continuous]:
            np.testing.assert_allclose(greeks(f,105),greeks(f,105,h=.025,b=.00005),atol=1e-5)

    def test_par(self):
        for n in (2,10):
            self.assertAlmostEqual(value(n,0),1e6)
            self.assertGreater(sensitivities(n)[2],0)

    def test_hedge(self):
        self.assertAlmostEqual(pnl(1,1)[1],pnl(-1,-1)[1],places=6)
        self.assertGreater(abs(pnl(20,80)[1]),abs(pnl(50,50)[1]))

    def test_no_lookahead(self):
        x = np.arange(270.)
        ref = rolling(x)
        x[251:] *= 10
        np.testing.assert_equal(ref[:2],rolling(x)[:2])

    def test_tail(self):
        f = forecast(np.arange(1.,101.),.95)
        np.testing.assert_allclose(f[0],[95,98])
        self.assertTrue((f[:,1]>=f[:,0]).all())
