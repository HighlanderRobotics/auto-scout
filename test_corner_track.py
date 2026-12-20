import unittest
from corner_track import route


class CornerTests(unittest.TestCase):
    def test_limit_absence(self):
        self.assertFalse(route({0:(100,30),17:(125,30)},{}))

    def test_limit_speed(self):
        self.assertFalse(route({0:(100,30),1:(150,30)},{}))

    def test_obstacle(self):
        self.assertFalse(route({0:(120,160),3:(180,160)},{1:[],2:[]}))

    def test_interpolation_and_collision(self):
        anchors = {0:(100,80),2:(120,80),4:(140,80)}
        self.assertEqual(route(anchors,{1:[],2:[],3:[]}),
                         {1:(110,80),2:(120,80),3:(130,80)})
        self.assertFalse(route(anchors,{1:[],2:[(120,80)],3:[]}))

    def test_bounded_adjustment(self):
        anchors = {0:(100,80),1:(115,80),2:(130,80)}
        p = route(anchors,{1:[(115,100)]})[1]
        self.assertTrue(71<=p[1]<=76)
