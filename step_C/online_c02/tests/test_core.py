"""Run at the root of C02_Online_BEV with python3 -B -m unittest discover -s tests -v."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation
from step_C.online_c02.clock import Clock, DT_US as D, H_US as H, OutsideWindow, ProtocolError
from step_C.online_c02.world import RearAxle, Scope, RecordedWorld, Actor
from step_C.online_c02.bridge import C01Adapter, rank_for_shadow
from step_C.online_c02.probe import expand

S=Scope("S2","run42","asset_and_map_rev1")
T=9_193_100_438
O=np.array([0.,0.,0.,0.,0.,0.,1.])


def pose(x=0,y=0,z=0,yaw=0):
    return np.r_[x,y,z,Rotation.from_euler('z',yaw,degrees=True).as_quat()]


def clock(n=176):
    return Clock(T,T+(n-1)*D,T+n*D)


def source(sample=None):
    a=Actor("bike",(2.,1.,1.),2,T+D,T+176*D)
    default=lambda t:(t,{"bike":pose(10,25,2,105)})
    return RecordedWorld(S,clock(),[a],sample or default)


def snap():
    return source().snapshot(RearAxle(S,T,pose(10,20,1,90)))


class ClockChecks(unittest.TestCase):
    def test_first_and_last(self):
        c=clock()
        self.assertEqual((c.nodes,c.intervals,c.tail),(113,112,63))
        self.assertEqual(list(c.ticks(T)),[T+i*D for i in range(1,65)])
        self.assertEqual(c.ticks(c.last)[-1], c.source_last)
        self.assertRaises(OutsideWindow,c.ticks,c.last+D)
        self.assertTrue(c.count_state(c.last))
        self.assertFalse(c.count_state(c.last+1))
        self.assertTrue(c.issue_control(c.last-D))
        self.assertFalse(c.issue_control(c.last))

    def test_source_longer_than_request(self):
        c=Clock(T,T+5*D,T+20*H)
        self.assertEqual((c.nodes,c.tail),(6,0))

    def test_no_round_up(self):
        c=Clock(T,T+80*D,T+H+D-1)
        self.assertEqual(c.nodes,1)
        self.assertEqual(c.intervals,0)
        self.assertRaises(OutsideWindow,Clock,T,T+80*D,T+H-1)

    def test_clock_errors(self):
        self.assertRaises(ProtocolError,clock().index,T+1)
        self.assertRaises(ProtocolError,clock().index,float(T))
        self.assertRaises(ProtocolError,Clock,T,T+1,T+H)


class WorldChecks(unittest.TestCase):
    def test_reverse_transform_and_yaw(self):
        a=snap()
        q=a.projected_boxes()
        assert_allclose(q['center'][0],[5,0,1],atol=1e-12)
        assert_allclose(q['yaw'],np.pi/12,atol=1e-12)
        assert_allclose(a.world(q['center']),a.poses[:,0,:3],atol=1e-12)
        self.assertEqual(q['tick'].tolist(),list(range(1,65)))

    def test_full_rotation(self):
        rot=Rotation.from_euler('xyz',[8,12,-30],degrees=True)
        xyz=np.array([4.,6.,-2.])
        b=source().snapshot(RearAxle(S,T,np.r_[xyz,rot.as_quat()]))
        pts=np.array([[12,4,-1],[2,1,1.]])
        assert_allclose(b.local(rot.apply(pts)+xyz),pts,atol=1e-12)

    def test_changed_rig_no_stale_bev(self):
        world=source()
        a=world.snapshot(RearAxle(S,T,O))
        b=world.snapshot(RearAxle(S,T,pose(1,2,0,-90)))
        self.assertTrue(np.shares_memory(a.poses,b.poses))
        assert_allclose(a.projected_boxes()['center'][0],[10,25,2])
        assert_allclose(b.projected_boxes()['center'][0],[-23,9,2],atol=1e-12)
        self.assertFalse(a.poses.flags.writeable)
        self.assertRaises(ValueError,a.poses.__setitem__,(0,0,0),123)

    def test_move_time(self):
        w=source(lambda t:(t,{"bike":pose((t-T)/D)}))
        for offset in (0,1,112):
            a=w.snapshot(RearAxle(S,T+offset*D,O))
            assert_allclose(a.poses[:,0,0], np.arange(1,65)+offset)
            self.assertEqual(a.times[-1],T+offset*D+H)

    def test_identity(self):
        other=Scope(S.scene,'repeat',S.source_revision)
        self.assertRaises(ProtocolError,source().snapshot,RearAxle(other,T,O))
        self.assertRaises(ProtocolError,RearAxle,S,T,np.zeros(7))
        self.assertRaises(ProtocolError,Actor,'EGO',(1,1,1),0,T,T+H)
        self.assertRaises(ProtocolError,RecordedWorld,S,clock(),[],lambda t:(t,{'EGO':O}))

    def test_empty_is_known(self):
        w=RecordedWorld(S,clock(),[],lambda t:(t,{}))
        a=w.snapshot(RearAxle(S,T,O))
        self.assertEqual(a.projected_boxes()['corners'].shape,(0,4,2))

    def test_spawn_despawn_and_entrance(self):
        k=Actor("car",(4.,2.,2.),0,T+62*D,T+64*D)
        def sample(t):
            return (t,{"car":pose(241.5-(t-k.first)/D*3)} if k.first<=t<=k.last else {})
        w=RecordedWorld(S,clock(),[k],sample)
        p=w.snapshot(RearAxle(S,T,O)).projected_boxes()
        self.assertEqual(p['tick'].tolist(),[62,63,64])
        self.assertLess(p['corners'][0,:,0].min(),240)
        self.assertGreater(p['center'][0,0],240)
        self.assertFalse(len(w.snapshot(RearAxle(S,T+64*D,O)).projected_boxes()['tick']))

    def test_gap_is_not_tail(self):
        self.assertRaises(ProtocolError,source,lambda t:(t,{} if t==T+60*D else {'bike':O}))
        self.assertRaises(ProtocolError,source,lambda t:(t+1,{'bike':O}))
        self.assertRaises(ProtocolError,source,lambda t:None)

    def test_margin_no_wraparound(self):
        p=expand(np.array([[0,0],[100,50]],int))
        inside={tuple(x) for x in p}
        self.assertIn((102,50),inside)
        self.assertNotIn((102,51),inside)
        self.assertNotIn((1279,0),inside)
        self.assertEqual(len(p),6+13)


class ContractGrid:
    """Test double for the C01 boundary, not the rasterization test."""
    LOW=np.array([-80.,-80.])
    HIGH=np.array([240.,80.])
    RES=.25
    calls=0
    def map_info(self,d):
        return d
    def environment(self,d,i,mp):
        self.calls+=1
        self.d=d
        return d
    def evaluate_grid(self,g):
        fields={k:np.zeros((6,64)) for k in ('obs','road','om','rm')}
        return fields,{}


class BridgeChecks(unittest.TestCase):
    def test_one_grid_six_originals(self):
        g=ContractGrid()
        off=pose(1.4,0,.75)
        def to_rig(x,r):
            return np.dstack([x[...,:2],np.arctan2(r[...,1,0],r[...,0,0])])
        bridge=C01Adapter(S,g,to_rig,edge=[[1,0,0],[2,2,0]],split=[0,2],lane=[[1,1,0]],
                          extent=[-100,-100,0,100,100,10],vehicle_size=[4,2,1.5],
                          rig_to_box=off,road_source='road_edge_proxy')
        r=np.tile(Rotation.from_euler('z',90,degrees=True).as_matrix(),(6,64,1,1))
        x=np.zeros((6,64,3))
        q=snap()
        data=bridge.query(q,scope=S,t_us=T,xyz=x,rot=r)
        self.assertEqual(g.calls,1)
        self.assertTrue(data["known"])
        self.assertEqual(g.d["rig"].shape,(1,7))
        self.assertTrue(np.isnan(g.d['actors'][0]).all())
        assert_allclose(g.d['actors'][1:],q.poses)
        assert_allclose(data["centers"][0,0],[0,1.4,.75],atol=1e-12)
        self.assertRaises(ProtocolError,bridge.query,q,scope=S,t_us=T+D,xyz=x,rot=r)
        data["known"]=False
        self.assertRaises(ProtocolError,rank_for_shadow,data,scope=S,t_us=T,edge_idx=2,
                          initial=None,progress=None,scoring=None)


if __name__=="__main__":
    unittest.main()
