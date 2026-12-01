"""
Input that is inconsistent or too long is refused, it doesn't make the library
use memory out of bounds. Some of these only show a failure when run under
AddressSanitizer, others also by the exception or the result.
"""

import os
import shutil
import tempfile
import unittest

import numpy as np

from optv.calibration import Calibration
from optv.correspondences import (MatchedCoords, correspondences,
    candidate_stats, set_candidate_limit)
from optv.image_processing import preprocess_image
from optv.imgcoord import image_coordinates
from optv.memory import set_memory_limit
from optv.orientation import (external_calibration, full_calibration,
    point_positions)
from optv.parameters import (ControlParams, SequenceParams, TargetParams,
    TrackingParams, VolumeParams)
from optv.segmentation import target_recognition
from optv.tracker import Tracker, set_track_candidates
from optv.tracking_framebuf import Frame, TargetArray, read_targets
from optv.transforms import convert_arr_metric_to_pixel


def control_params(num_cams, size=(1000, 1000)):
    cpar = ControlParams(num_cams)
    cpar.set_image_size(size)
    cpar.set_pixel_size((0.01, 0.01))
    mm = cpar.get_multimedia_params()
    mm.set_n1(1.)
    mm.set_layers([1.], [1.])
    mm.set_n3(1.)
    return cpar


def scene(num_cams, num_targs, cpar_cams=None, reset_numbers=True, first_pnr=0,
          eps=0.05):
    """Arguments for correspondences(), of random targets."""
    cpar = control_params(cpar_cams or num_cams)
    vpar = VolumeParams()
    vpar.set_X_lay([-60, 60])
    vpar.set_Zmin_lay([-10, -10])
    vpar.set_Zmax_lay([10, 10])
    vpar.set_eps0(eps)
    vpar.set_corrmin(1.)
    for setter in (vpar.set_cn, vpar.set_cnx, vpar.set_cny, vpar.set_csumg):
        setter(0.02)

    rng = np.random.default_rng(1)
    targs, flat, cals = [], [], []
    for cam in range(num_cams):
        ang = np.radians(-30 + 15*cam)
        cal = Calibration()
        cal.set_pos(np.r_[500*np.sin(ang), 0., 500*np.cos(ang)])
        cal.set_angles(np.r_[0., ang, 0.])
        cal.set_primary_point(np.r_[0., 0., 50.])
        cal.set_glass_vec(np.r_[1e-4, 1e-5, 60.])
        cal.set_affine_trans(np.r_[1., 0.])
        arr = TargetArray(num_targs)
        for tix, targ in enumerate(arr):
            targ.set_pos(rng.uniform(0, 1000, 2))
            targ.set_pnr(tix + first_pnr)
            targ.set_pixel_counts(9, 3, 3)
            targ.set_sum_grey_value(90)
        targs.append(arr)
        cals.append(cal)
        flat.append(MatchedCoords(arr, cpar, cal, reset_numbers=reset_numbers))
    return targs, flat, cals, vpar, cpar


class TestNames(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_setters(self):
        """long names fit, longer ones are refused, as are wrong cameras"""
        cpar, spar = ControlParams(4), SequenceParams(num_cams=4)
        for getter, setter in (
            (cpar.get_img_base_name, cpar.set_img_base_name),
            (cpar.get_cal_img_base_name, cpar.set_cal_img_base_name),
            (spar.get_img_base_name, spar.set_img_base_name)):
            for name in ('', 'short', 'x'*4095, 'אבג'):
                setter(3, name)
                self.assertEqual(getter(3), name)
            # It is bytes that count, not characters.
            for name in ('x'*4096, 'א'*2048):
                with self.assertRaises(ValueError):
                    setter(0, name)
            for cam in (-1, 4):
                with self.assertRaises(IndexError):
                    setter(cam, 'x')
                self.assertIsNone(getter(cam))

    def test_parameter_files(self):
        """names from files, and the object is unchanged by a failure"""
        fname = os.path.join(self.dir, 'control.par')
        rest = '1\n0\n0\n10\n20\n.1\n.1\n0\n1\n1\n1\n1\n'
        cpar = ControlParams(2)
        with open(fname, 'w') as f:
            f.write('2\n' + ('y'*4095 + '\n')*4 + rest)
        cpar.read_control_par(fname)
        self.assertEqual(cpar.get_img_base_name(1), 'y'*4095)
        self.assertEqual(cpar.get_image_size(), (10, 20))

        for content in ('2\n' + ('y'*4096 + '\n')*4 + rest, '2\na\n', '', '0\n'):
            with open(fname, 'w') as f:
                f.write(content)
            with self.assertRaises(IOError):
                cpar.read_control_par(fname)
            self.assertEqual(cpar.get_image_size(), (10, 20))

        missing = os.path.join(self.dir, 'missing')
        for read in (cpar.read_control_par, TrackingParams().read_track_par,
                     VolumeParams().read_volume_par,
                     lambda f: SequenceParams(num_cams=2).read_sequence_par(f, 2)):
            with self.assertRaises(IOError):
                read(missing)

    def test_target_files(self):
        base = os.path.join(self.dir, 'c.')
        with self.assertRaises(IOError):
            read_targets(base, 1)
        for content in ('', '50\n0 1 2 3 4 5 6 -1\n', '-1\n', 'x\n'):
            with open(base + '0001_targets', 'w') as f:
                f.write(content)
            with self.assertRaises(IOError):
                read_targets(base, 1)
        for long_name in ('z'*400, 'z'*9000):
            with self.assertRaises(IOError):
                TargetArray(3).write(os.path.join(
                    self.dir, long_name).encode(), 1)
            with self.assertRaises(IOError):
                read_targets(os.path.join(self.dir, long_name), 1)

    def test_tracker_names_outlive_the_call(self):
        """the tracker uses the names it was given, long after"""
        _, _, cals, vpar, cpar = scene(2, 3)
        spar = SequenceParams(image_base=[os.path.join(self.dir, 'c%d.' % c)
            for c in range(2)], frame_range=(1, 4))
        for c in range(2):
            for frame in range(1, 5):
                TargetArray(0).write(
                    os.path.join(self.dir, 'c%d.' % c).encode(), frame)
        out = self.dir + '/./'*60
        naming = {k: out + k for k in ('corres', 'linkage', 'prio')}
        for frame in range(1, 5):
            with open('%s.%d' % (naming['corres'], frame), 'w') as f:
                f.write('1\n1 0.0 0.0 0.0 -1 -1 -1 -1\n')
        tracker = Tracker(cpar, vpar, TrackingParams(), spar, cals, naming)
        del naming
        junk = [b'j'*n for n in range(150, 400)]
        tracker.full_forward()
        self.assertTrue(os.path.exists(os.path.join(self.dir, 'linkage.2')))
        del junk

        with self.assertRaises(ValueError):
            Tracker(cpar, vpar, TrackingParams(), spar, cals, {'prio': 'q'*9000})


class TestMatching(unittest.TestCase):
    def test_any_number_of_cameras(self):
        """1-4 cameras, also when the matches are many and ambiguous"""
        for num_cams in (1, 2, 3, 4):
            for eps in (0.05, 0.4):
                args = scene(num_cams, 300, eps=eps)
                pos, ids, num = correspondences(*args)
                self.assertEqual(num, sum(p.shape[1] for p in pos))
        self.assertGreater(correspondences(*scene(3, 900, eps=1.2))[2], 0)

    def test_single_camera_positions(self):
        """the returned positions are those of the targets, both x and y"""
        args = scene(1, 20)
        pos, ids, num = correspondences(*args)
        self.assertEqual(num, 20)
        np.testing.assert_array_equal(
            pos[0][0], [args[0][0][int(i)].pos() for i in ids[0][0]])

    def test_memory_error(self):
        """whatever the limit, a result is either complete or an error"""
        full = correspondences(*scene(4, 300))[1]
        errors = 0
        try:
            for limit in [10**k for k in range(3, 9)] + [5*10**6, 2*10**7]:
                set_memory_limit(limit)
                try:
                    result = correspondences(*scene(4, 300))[1]
                except MemoryError as err:
                    errors += 1
                    self.assertIn('This computer', str(err))
                else:
                    for a, b in zip(full, result):
                        np.testing.assert_array_equal(a, b)
        finally:
            set_memory_limit(None)
        self.assertTrue(0 < errors < 8, errors)

    def test_stats_of_a_failed_call(self):
        """the statistics are of the last call, also if it failed at once"""
        correspondences(*scene(4, 300))
        self.assertEqual(candidate_stats()['searches'], 1800)
        try:
            set_candidate_limit(7)
            set_memory_limit(1000)
            with self.assertRaises(MemoryError):
                correspondences(*scene(2, 50))
        finally:
            set_memory_limit(None)
            set_candidate_limit(None)
        self.assertEqual(candidate_stats()['searches'], 0)
        self.assertEqual(candidate_stats()['limit'], 7)

    def test_inconsistent_input(self):
        targs, flat, cals, vpar, cpar = scene(4, 50)
        bad = [
            scene(5, 10), scene(2, 10, cpar_cams=4), scene(4, 10, cpar_cams=2),
            (targs[:3], flat, cals, vpar, cpar),
            (targs, flat[:3], cals, vpar, cpar),
            (targs, flat, cals[:3], vpar, cpar), ([], [], [], vpar, cpar),
            ([TargetArray(20)] + targs[1:], flat, cals, vpar, cpar),
            (targs[:3] + [TargetArray(90)], flat, cals, vpar, cpar),
            scene(4, 50, None, False, 10**7), scene(4, 50, None, False, -20),
            scene(4, 50, None, False, 1), scene(1, 50, None, False, 1)]
        for args in bad:
            with self.assertRaises(ValueError):
                correspondences(*args)

    def test_no_targets(self):
        targs, flat, cals, vpar, cpar = scene(4, 50)
        targs[1] = TargetArray(0)
        targs[1].sort_y()
        flat[1] = MatchedCoords(targs[1], cpar, cals[1])
        pos, ids, num = correspondences(targs, flat, cals, vpar, cpar)
        self.assertEqual(pos[0].shape[1], 0)
        self.assertTrue((ids[1][1] == -1).all())
        self.assertEqual(correspondences(*scene(4, 0))[2], 0)


class TestValues(unittest.TestCase):
    def test_lengths(self):
        vpar, mm = VolumeParams(), ControlParams(4).get_multimedia_params()
        for setter in (vpar.set_X_lay, vpar.set_Zmin_lay, vpar.set_Zmax_lay):
            setter([1., 2.])
            for wrong in ([1.], [1., 2., 3.], [1.]*50):
                with self.assertRaises(ValueError):
                    setter(wrong)
        mm.set_layers([1., 1.1, 1.2], [1., 2., 3.])
        for wrong in (4, 50):
            with self.assertRaises(ValueError):
                mm.set_layers([1.]*wrong, [1.]*wrong)
        tpar = TargetParams()
        for wrong in (-1, 5, 500):
            with self.assertRaises(ValueError):
                tpar.get_grey_thresholds(wrong)

    def test_calibration(self):
        cal = Calibration()
        for setter, num in ((cal.set_pos, 3), (cal.set_angles, 3),
            (cal.set_primary_point, 3), (cal.set_radial_distortion, 3),
            (cal.set_decentering, 2), (cal.set_affine_trans, 2),
            (cal.set_glass_vec, 3)):
            for wrong in (num - 1, num + 1, 100):
                with self.assertRaises(ValueError):
                    setter(np.zeros(wrong))


class TestTracking(unittest.TestCase):
    """Tracking of whole scenes, from files with known positions."""
    FRAMES = range(1, 6)

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        _, _, self.cals, self.vpar, self.cpar = scene(4, 1)
        self.naming = {k: os.path.join(self.dir, k)
            for k in ('corres', 'linkage', 'prio')}

    def tearDown(self):
        set_track_candidates(None)
        shutil.rmtree(self.dir)

    def write(self, positions):
        """positions - of frame, an (n,3) array."""
        mm = self.cpar.get_multimedia_params()
        for frame in self.FRAMES:
            pos = positions(frame)
            ix = np.empty((len(pos), 4), dtype=int)
            for cam, cal in enumerate(self.cals):
                pix = convert_arr_metric_to_pixel(
                    image_coordinates(pos, cal, mm), self.cpar)
                order = np.argsort(pix[:, 1], kind='stable')
                ix[order, cam] = np.arange(len(pos))
                arr = TargetArray(len(pos))
                for targ, part in zip(arr, order):
                    targ.set_pos(pix[part])
                    targ.set_pnr(ix[part, cam])
                    targ.set_tnr(part)
                    targ.set_pixel_counts(9, 3, 3)
                    targ.set_sum_grey_value(90)
                arr.write(self.base(cam).encode(), frame)
            with open('%s.%d' % (self.naming['corres'], frame), 'w') as f:
                f.write('%d\n' % len(pos))
                for num, (x, i) in enumerate(zip(pos, ix)):
                    f.write('%d %f %f %f %d %d %d %d\n' % (num + 1, *x, *i))

    def base(self, cam):
        return os.path.join(self.dir, 'c%d.' % cam)

    def tracker(self, add_particle=0):
        tpar = TrackingParams(velocity_lims=[[-3., 3.]]*3, accel_lim=0.5,
            angle_lim=120., add_particle=add_particle)
        spar = SequenceParams(image_base=[self.base(c) for c in range(4)],
            frame_range=(self.FRAMES[0], self.FRAMES[-1]))
        return Tracker(self.cpar, self.vpar, tpar, spar, self.cals, self.naming)

    def links(self, frame):
        return np.loadtxt('%s.%d' % (self.naming['linkage'], frame),
            skiprows=1, ndmin=2)[:, :2].astype(int)

    def test_candidates_are_used(self):
        """a particle whose continuation isn't among the nearest 4"""
        rng = np.random.default_rng(4)
        still = rng.uniform(-0.3, 0.3, (7, 3))
        self.write(lambda f: np.vstack(([[1.5*(f - 1), 0., 0.]], still)))

        self.tracker().full_forward()
        self.assertNotEqual(self.links(1)[0, 1], 0)
        set_track_candidates(8)
        self.tracker().full_forward()
        self.assertEqual(self.links(1)[0, 1], 0)

        # and among more than fit in the default buffers of all cameras
        # (on a shell, so that no two of them make a straight path)
        still = rng.normal(size=(24, 3))
        still *= 0.55 / np.linalg.norm(still, axis=1)[:, None]
        self.write(lambda f: np.vstack(([[1.5*(f - 1), 0., 0.]], still)))
        set_track_candidates(8)
        self.tracker().full_forward()
        self.assertNotEqual(self.links(1)[0, 1], 0)
        set_track_candidates(32)
        self.tracker().full_forward()
        self.assertEqual(self.links(1)[0, 1], 0)

    def test_dangling_numbers(self):
        """files that refer to particles that don't exist, both ways"""
        self.write(lambda f: np.array([[0.1*f, 0., 0.], [0.1*f, 5., 0.]]))
        for frame in self.FRAMES:
            for name, prio in (('linkage', ''), ('prio', ' 4')):
                with open('%s.%d' % (self.naming[name], frame), 'w') as f:
                    f.write('2\n' + '-1 100000000 0. 0. 0.%s\n'
                        '100000000 -2 0. 0. 0.%s\n' % (prio, prio))
        self.tracker().full_backward()

        # Only the particle that would be linked to has a wrong number.
        self.write(lambda f: np.array([[0.1*f, 0., 0.]]))
        for frame in self.FRAMES:
            prev, next_ = {4: (-1, 0), 3: (100000000, -2)}.get(frame, (-1, -2))
            for name, prio in (('linkage', ''), ('prio', ' 4')):
                with open('%s.%d' % (self.naming[name], frame), 'w') as f:
                    f.write('1\n%d %d 0. 0. 0.%s\n' % (prev, next_, prio))
        self.tracker().full_backward()

        self.write(lambda f: np.array([[0.1*f, 0., 0.], [0.1*f, 5., 0.]]))
        for frame in self.FRAMES:
            arr = read_targets(self.base(2), frame)
            arr[1].set_tnr(100000000)
            arr[0].set_tnr(-100000000)
            arr.write(self.base(2).encode(), frame)
            with open('%s.%d' % (self.naming['corres'], frame), 'w') as f:
                f.write('2\n1 %f 0. 0. 100000000 0 0 -7\n'
                    '2 %f 5. 0. 1 1 1 1\n' % (0.1*frame, 0.1*frame))
        self.tracker().full_forward()
        self.assertEqual(len(self.links(2)), 2)

    def read_all(self):
        return {f: open(os.path.join(self.dir, f)).read()
            for f in os.listdir(self.dir)}

    def test_empty_frame_keeps_its_targets(self):
        """a frame without particles neither loses targets nor gets others"""
        self.write(lambda f: np.array([[0.1*f, 0., 0.], [0.1*f, 5., 0.]]))
        with open('%s.3' % self.naming['corres'], 'w') as f:
            f.write('0\n')
        before = [[(t.pos(), t.count_pixels()) for t in read_targets(self.base(0), fr)]
            for fr in self.FRAMES]
        for run in range(2): # the buffer is not empty for the second
            tracker = self.tracker()
            tracker.full_forward()
            tracker.full_forward()
            tracker.full_backward()
            after = [[(t.pos(), t.count_pixels())
                for t in read_targets(self.base(0), fr)] for fr in self.FRAMES]
            self.assertEqual(before, after)
        with open('%s.3' % self.naming['corres']) as f:
            self.assertIn(f.read().split(), (['0'], ['-1']))

    def test_damaged_files_are_kept(self):
        """a file that can't be read is an error, it's not written over"""
        self.write(lambda f: np.array([[0.1*f, 0., 0.], [0.1*f, 5., 0.]]))
        self.tracker().full_forward()
        good = self.read_all()
        num = 0
        for name, run in (('corres', 'full_forward'), ('corres', 'full_backward'),
            ('corres', 'full_forward_3d'),
            ('linkage', 'full_backward'), ('prio', 'full_backward'),
            ('c1.', 'full_forward'), ('c1.', 'full_backward')):
            fname = ('c1.0003_targets' if name == 'c1.' else name + '.3')
            content = good[fname]
            for damaged in (content[:len(content)*2//3], 'nonsense',
                content.replace('\n', '\nx', 1), None):
                if damaged is None and (name in ('corres', 'c1.')):
                    continue # a missing frame is legitimate
                for f, text in good.items():
                    with open(os.path.join(self.dir, f), 'w') as out:
                        out.write(text)
                path = os.path.join(self.dir, fname)
                if damaged is None:
                    os.remove(path)
                else:
                    with open(path, 'w') as out:
                        out.write(damaged)
                with self.assertRaises(IOError) as ctx:
                    getattr(self.tracker(), run)()
                self.assertIn(os.path.join(self.dir, name), str(ctx.exception))
                if damaged is not None:
                    with open(path) as f:
                        self.assertEqual(f.read(), damaged)
                if run == 'full_backward':
                    with open('%s.3' % self.naming['corres']) as f:
                        self.assertNotIn(f.read().split()[0], ('0', '-1'))
                num += 1
        self.assertEqual(num, 23)

    def test_unwritable_results(self):
        """results that can't be written are an error, targets aren't"""
        self.write(lambda f: np.array([[0.1*f, 0., 0.], [0.1*f, 5., 0.]]))
        for name in ('linkage', 'prio'):
            naming = dict(self.naming)
            naming[name] = os.path.join(self.dir, 'no_such_folder', name)
            self.naming, keep = naming, self.naming
            for run in ('full_forward', 'full_forward_3d'):
                with self.assertRaises(IOError) as ctx:
                    getattr(self.tracker(), run)()
                self.assertIn('no_such_folder', str(ctx.exception))
            self.naming = keep

        if not hasattr(os, 'geteuid') or os.geteuid() == 0:
            return # permissions don't apply
        for frame in self.FRAMES:
            os.chmod(self.base(0) + '%04d_targets' % frame, 0o444)
        self.tracker().full_forward()
        self.assertEqual(len(self.links(2)), 2)

    def test_backward_adds_particles(self):
        """a particle missing in one frame is completed by backward tracking"""
        self.write(lambda f: np.array([[0.1*f, 0., 0.]]))
        mm = self.cpar.get_multimedia_params()
        # In frame 2 it is detected, but not matched.
        with open('%s.2' % self.naming['corres'], 'w') as f:
            f.write('1\n1 9. 9. 9. -1 -1 -1 -1\n')
        for cam in range(4):
            arr = read_targets(self.base(cam), 2)
            arr[0].set_tnr(-1)
            arr.write(self.base(cam).encode(), 2)
        for frame in self.FRAMES:
            prev, next_ = {3: (-1, 0), 4: (0, 0), 5: (0, -2)}.get(frame, (-1, -2))
            for name, prio in (('linkage', ''), ('prio', ' 4')):
                with open('%s.%d' % (self.naming[name], frame), 'w') as f:
                    f.write('1\n%d %d 0. 0. 0.%s\n' % (prev, next_, prio))
        self.tracker(add_particle=1).full_backward()
        found = np.loadtxt('%s.2' % self.naming['corres'], skiprows=1, ndmin=2)
        self.assertEqual(len(found), 2)
        np.testing.assert_allclose(found[1, 1:4], [0.2, 0., 0.], atol=0.01)
        self.assertEqual(self.links(3)[0, 0], 1)
        self.assertEqual(self.links(2)[1, 1], 0)

    def test_memory_errors(self):
        """too little memory is always an error that says what the needs are"""
        self.write(lambda f: np.array([[0.1*f, 0., 0.]]))
        self.tracker().full_forward()
        before = self.read_all()
        tracker = self.tracker()
        big = '%s.%d' % (self.naming['corres'], 2)
        with open(big, 'w') as f:
            f.write('30000\n' + '1 0. 0. 0. -1 -1 -1 -1\n'*30000)
        try:
            set_memory_limit(1000)
            for run in (tracker.full_forward, tracker.full_forward_3d,
                tracker.restart, tracker.full_backward, self.tracker):
                with self.assertRaises(MemoryError) as ctx:
                    run()
                message = str(ctx.exception)
                for part in ('memory budget', 'Reduce', 'This computer',
                    'GB of memory', 'available now', 'no fixed limit'):
                    self.assertIn(part, message)
        finally:
            set_memory_limit(None)
        after = self.read_all()
        del before['corres.2'], after['corres.2']
        self.assertEqual(before, after)

    def test_many_particles(self):
        """tracking of 25000 forward and back, links stay as they were"""
        grid = np.array([(x, y, z) for x in range(50) for y in range(50)
            for z in range(10)], dtype=float) - [25., 25., 5.]
        self.write(lambda f: grid + [0.2*f, 0., 0.])
        tracker = self.tracker()
        tracker.full_forward_3d()
        before = [self.links(f) for f in self.FRAMES]
        np.testing.assert_array_equal(before[1][:, 1], np.arange(len(grid)))
        tracker.full_backward()
        for frame, links in zip(self.FRAMES, before):
            np.testing.assert_array_equal(self.links(frame), links)


class TestLifetime(unittest.TestCase):
    def test_target_outlives_array(self):
        """a target keeps the memory of its array"""
        def single():
            arr = TargetArray(2000)
            arr[7].set_pos((3., 4.))
            return arr[7]
        targ = single()
        junk = [TargetArray(2000) for _ in range(20)]
        self.assertEqual(targ.pos(), (3., 4.))
        targ.set_pnr(5)
        self.assertEqual({t.pnr() for a in junk for t in a}, {0})

    def test_frame_not_read(self):
        frame = Frame(4)
        with self.assertRaises(ValueError):
            frame.positions()
        with self.assertRaises(ValueError):
            frame.target_positions_for_camera(0)


class TestOtherInput(unittest.TestCase):
    def test_images(self):
        cpar = control_params(4, (64, 48))
        tpar = TargetParams(gvthresh=[50]*4, pixel_count_bounds=(1, 50),
            xsize_bounds=(1, 20), ysize_bounds=(1, 20), min_sum_grey=1, discont=5)
        image = np.zeros((48, 64), np.uint8)
        image[20, 30:32] = 255
        expected = target_recognition(image, tpar, 0, cpar)[0].pos()
        wide = np.zeros((48, 128), np.uint8)
        wide[:, ::2] = image

        # however it is stored
        for same in (np.asfortranarray(image), wide[:, ::2], image[::-1][::-1]):
            found = target_recognition(same, tpar, 0, cpar)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].pos(), expected)
            np.testing.assert_array_equal(
                preprocess_image(same, 1, cpar, 3),
                preprocess_image(image, 1, cpar, 3))

        out = np.zeros_like(image)
        self.assertIs(preprocess_image(image, 1, cpar, 3, None, out), out)
        np.testing.assert_array_equal(out, preprocess_image(image, 1, cpar, 3))

        for cam in (-1, 4):
            with self.assertRaises(ValueError):
                target_recognition(image, tpar, cam, cpar)
        for small in (image[:40], image[:, :40]):
            with self.assertRaises(ValueError):
                target_recognition(small, tpar, 0, cpar)
            with self.assertRaises(ValueError):
                target_recognition(small, tpar, 0, cpar,
                    (0, small.shape[1]), (0, small.shape[0]))
            with self.assertRaises(ValueError):
                preprocess_image(small, 1, cpar, 3)
        for x, y in (((-1, 64), None), ((0, 65), None), (None, (0, 49))):
            with self.assertRaises(ValueError):
                target_recognition(image, tpar, 0, cpar, x, y)

    def test_frames_and_trackers(self):
        with self.assertRaises(ValueError):
            Frame(5, b'a', b'b', None, [b'c']*5, 1)
        with self.assertRaises(ValueError):
            Frame(4, b'a', b'b', None, [b'c'], 1)

        _, _, cals, vpar, cpar = scene(4, 3)
        spar = SequenceParams(image_base=['a']*4, frame_range=(1, 9))
        tpar = TrackingParams()
        for args in ((cpar, vpar, tpar, spar, cals[:2]),
                     (cpar, vpar, tpar, SequenceParams(num_cams=2), cals),
                     (ControlParams(5), vpar, tpar, SequenceParams(num_cams=5),
                      cals + cals[:1])):
            with self.assertRaises(ValueError):
                Tracker(*args)

    def test_orientation(self):
        targs, _, cals, vpar, cpar = scene(4, 3)
        rand = np.random.default_rng(2).random
        with self.assertRaises(ValueError):
            external_calibration(cals[0], rand((40, 3)), rand((4, 2)), cpar)
        with self.assertRaises(ValueError):
            external_calibration(cals[0], rand((40, 2)), rand((40, 2)), cpar)
        with self.assertRaises(ValueError):
            external_calibration(cals[0], rand((40, 3)), rand((40, 1)), cpar)
        with self.assertRaises(ValueError):
            full_calibration(cals[0], rand((40, 3)), targs[0], cpar)
        for shape in ((50, 4, 2), (50, 2, 1)):
            with self.assertRaises(ValueError):
                point_positions(rand(shape), cpar, cals[:2], vpar)


if __name__ == '__main__':
    unittest.main()
