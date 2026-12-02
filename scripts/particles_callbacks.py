import numpy as np

# =====================================================================
#  청록 (ITS) - TouchDesigner particle visual performance
#  "하나의 입자가 생명력을 얻어, 영원한 봄을 피우는 이야기"
#
#  기억의 탄생 -> 순수한 기억 -> 감정의 축적 -> 청춘의 확장 -> 변화와 성장
#  -> 감정의 재축적 -> 시간과 회상 -> 영원한 봄 -> 새로운 시작
#
#  One particle system for the whole song (9 sections, 03:26).
#  Section bounds and user controls live in the 'cues' table DAT.
#  Shapes are built in screen space (x right, y up, z toward camera) and
#  counter-rotated at the end so compositions stay framed while particles_geo spins.
#  Every pose is a pure function of song time, so preview_time can scrub freely.
# =====================================================================

N = 8000
VER = 11
NR = 28

PLAN = (0.0, 21.0, 41.0, 58.0, 77.0, 105.0, 124.0, 143.0, 187.0, 206.0)
BOUND_CUES = ('intro_end', 'verse1_end', 'pre1_end', 'chorus_end', 'verse2_end',
			  'pre2_end', 'bridge_end', 'final_end', 'outro_end')

def _c(r, g, b):
	return np.array([[r], [g], [b]])

# palette: 어둠 -> 연두 -> 청록 -> 푸른 청록 -> 밝은 청록
DGREEN = _c(0.08, 0.32, 0.18)
YGREEN = _c(0.50, 0.88, 0.40)
TEAL = _c(0.08, 0.82, 0.70)
BTEAL = _c(0.08, 0.55, 0.90)
LTEAL = _c(0.55, 1.00, 0.92)
# lotus: pink petals, cream base, yellow seed pod
PINK = _c(1.00, 0.20, 0.52)
LPINK = _c(1.00, 0.45, 0.68)
CREAM = _c(1.00, 0.82, 0.42)
GOLD = _c(1.00, 0.76, 0.18)
LEAF = _c(0.22, 0.80, 0.36)
# pre-chorus 2: every spiral line its own colour (fusion)
LINE_C = np.hstack([_c(0.12, 0.88, 0.74), _c(0.18, 0.62, 0.95), _c(0.50, 0.90, 0.48), _c(0.45, 0.52, 1.00)])   # teal / sky blue / spring green / periwinkle
LINE_MAP = [np.array([0, 1, 2]), np.array([0, 2]), np.array([0, 1, 2, 3]), np.array([1, 3])]
LINE_N = [3, 2, 4, 2]
WHITE = _c(0.85, 1.00, 0.97)


def onSetupParameters(scriptOp):
	return

def onPulse(par):
	return


# ---------------------------------------------------------------------
#  helpers
# ---------------------------------------------------------------------
def sm(x):
	x = np.clip(x, 0.0, 1.0)
	return x * x * (3 - 2 * x)

def fsm(x):
	return float(sm(x))

def mix(a, b, w):
	return a * (1 - w) + b * w

def _frac(x):
	return x - np.floor(x)

def _bez(A, M, B, q):
	# quadratic bezier: particles travel on curves instead of straight lerps
	return A * (1 - q) ** 2 + M * (2 * (1 - q) * q) + B * q ** 2

def _integ(fn, a, b, n=200):
	# integral of a speed curve -> rotation phases that speed up / slow down smoothly
	if b <= a:
		return 0.0
	s = np.linspace(a, b, n)
	y = fn(s)
	return float(np.sum((y[1:] + y[:-1]) * 0.5) * (s[1] - s[0]))

def rot_x(P, a):
	c, s = np.cos(a), np.sin(a)
	return np.vstack([P[0], c * P[1] - s * P[2], s * P[1] + c * P[2]])

def rot_y(P, a):
	c, s = np.cos(a), np.sin(a)
	return np.vstack([c * P[0] + s * P[2], P[1], -s * P[0] + c * P[2]])

def rot_z(P, a):
	c, s = np.cos(a), np.sin(a)
	return np.vstack([c * P[0] - s * P[1], s * P[0] + c * P[1], P[2]])

def _row(x):
	return np.full(N, x, dtype=float)


class Ctx:
	pass

def make_ctx(st, cues):
	c = Ctx()
	c.st = st
	c.R, c.D, c.BL, c.PH = st['R'], st['D'], st['BL'], st['PH']
	c.b = [0.0] + [cues.get(n, PLAN[i + 1]) for i, n in enumerate(BOUND_CUES)]
	c.spd = cues.get('motion_speed', 1.0)
	c.cues = cues
	c.key = tuple(c.b) + (c.spd,)
	return c

def T(c, i, x):
	# plan time x (from the direction document) inside section i -> actual song time,
	# stretched if the section bounds in 'cues' are changed
	A, B = PLAN[i], PLAN[i + 1]
	return c.b[i] + (x - A) * (c.b[i + 1] - c.b[i]) / (B - A)

def frozen(c, name, fn, at):
	cache = c.st.setdefault('cache', {})
	k = (name, c.key)
	if k not in cache:
		cache[k] = fn(c, at)
	return cache[k]

def birth_times(c):
	# birth rate grows from the intro until just before the first chorus
	return np.interp(c.R[0], [0.0, 0.08, 0.14, 0.32, 0.55, 0.75, 1.0],
					 [T(c, 0, 5), T(c, 0, 12), T(c, 0, 17), T(c, 0, 21), T(c, 1, 33), T(c, 2, 46), T(c, 2, 55)])

def core(c, P, col, size, I, tm, center=(0.0, 0.0, 0.0), tint=None, halo=None):
	# the single light (particle 0) + a soft halo (1..59). Intro and outro share it.
	P = P.copy(); col = col.copy(); size = np.array(size, dtype=float).copy()
	cen = np.array(center, dtype=float).reshape(3, 1)
	I = max(float(I), 0.0)
	Ic = min(I, 2.2)
	tint = WHITE if tint is None else tint
	P[:, 0:1] = cen
	P[:, 1:60] = cen + c.BL[:, 1:60] * (0.05 + 0.05 * Ic)
	size[0] = 0.035 * Ic ** 0.7 * (1.0 + 0.06 * np.sin(1.7 * tm))
	col[:, 0:1] = tint * min(0.4 + 0.45 * I, 1.1)
	size[1:60] = 0.075 * Ic ** 0.7
	col[:, 1:60] = (TEAL if halo is None else halo) * 0.014 * Ic
	return P, col, size


# ---------------------------------------------------------------------
#  1. 00:00-00:21  INTRO - 기억의 탄생
#     dark -> one small light -> tiny particles born around it -> float up
# ---------------------------------------------------------------------
def sec_intro(c, t):
	R, D, PH = c.R, c.D, c.PH
	tm = t * c.spd
	tb = birth_times(c)
	age = t - tb
	born = sm(age / 1.5)
	late = np.clip((tb - T(c, 0, 5)) / (T(c, 0, 21) - T(c, 0, 5)), 0.0, 1.0)
	r0 = (0.25 + 1.0 * R[2] ** 0.7) * (0.6 + 0.8 * late)
	spawn = D * np.array([[1.0], [0.75], [0.6]]) * r0
	q = sm(age / 2.5)                                   # emerges out of the light
	P = spawn * q
	P = P + 0.12 * np.vstack([np.sin(0.21 * tm + PH[0]), np.sin(0.17 * tm + PH[1]), np.sin(0.13 * tm + PH[2])]) * q
	rise = np.maximum(t - np.maximum(tb, T(c, 0, 12)), 0.0)   # 00:12~ slowly floats upward
	P[1] = P[1] + (0.05 + 0.07 * R[3]) * rise
	P[0] = P[0] + 0.04 * np.sin(0.5 * rise + PH[0]) * rise
	col = mix(DGREEN, LTEAL, R[4]) * (0.45 + 0.55 * R[5])
	size = (0.004 + 0.008 * R[6] ** 2) * born
	I = fsm((t - T(c, 0, 0.8)) / 4.0) * (1.0 + 0.2 * fsm((t - T(c, 0, 17)) / 4.0))
	# 00:16.5~00:21  everything sinks into a glowing base at the bottom, ready to rise at 00:21
	B0 = base_pool(c, t)
	qd = sm((t - T(c, 0, 16.5) - 1.8 * R[14]) / 2.5)
	Md = 0.5 * (P + B0) + np.vstack([0.4 * (R[15] - 0.5), _row(0.25), 0.4 * (R[16] - 0.5)])
	P = _bez(P, Md, B0, qd)
	col = mix(col, mix(TEAL, LTEAL, 0.5 + 0.5 * R[4]) * (0.55 + 0.35 * R[5]), qd)
	cy = -1.95 * fsm((t - T(c, 0, 16.5)) / 4.0)
	P, col, size = core(c, P, col, size, I, tm, center=(0.0, cy, 0.0))
	return P, col, size, 0.55, 0.0, 0.15


# ---------------------------------------------------------------------
#  2. 00:21-00:41  VERSE 1 - 순수한 기억
#     condense into a glowing base -> a wire-mesh ribbon column builds upward
# ---------------------------------------------------------------------
def column_pose(c, t):
	# a wire-mesh ribbon sculpture rising like a column (reference: glowing mesh ribbons on a pedestal)
	# three ribbon strands spiral around a vertical axis: wide bowl at the bottom, waist, then a twisting top
	R, PH = c.R, c.PH
	tm = t * c.spd
	ns = 3
	strand = np.floor(R[7] * ns)
	u = R[8]
	line = R[9] < 0.62                                   # long mesh lines vs cross rungs -> reads as a net
	v_line = (np.floor(R[10] * 7) / 6.0) * 2 - 1
	v_rung = R[10] * 2 - 1
	u_rung = (np.floor(u * 46) + 0.5) / 46
	uu = np.where(line, u, u_rung)
	vv = np.where(line, v_line, v_rung)
	y = -1.85 + 3.9 * uu
	rprof = 0.38 + 0.95 * np.exp(-((y + 1.05) / 0.75) ** 2) + 0.45 * np.exp(-((y - 0.9) / 0.55) ** 2)
	th = strand * (2 * np.pi / ns) + 1.7 * y + 0.18 * tm + 0.25 * np.sin(0.4 * tm + strand)
	width = 0.42 * (0.6 + 0.6 * np.exp(-((y + 1.05) / 0.8) ** 2))
	rr = rprof + vv * width * 0.35
	yy = y + vv * width * 0.9
	P = np.vstack([rr * np.cos(th), yy, rr * np.sin(th)])
	P = P + 0.015 * np.vstack([np.sin(0.9 * tm + PH[0]), np.sin(0.8 * tm + PH[1]), np.sin(0.7 * tm + PH[2])])
	return P, uu, line

def base_pool(c, t):
	# glowing disc at the bottom where everything condenses first
	R = c.R
	tm = t * c.spd
	ra = 0.12 + 0.8 * np.sqrt(R[11])
	an = R[12] * 2 * np.pi + 0.3 * tm * (1.2 - 0.5 * R[11])
	return np.vstack([ra * np.cos(an), -1.95 + 0.06 * (R[13] - 0.5) + 0.04 * np.sin(2.0 * tm + an), ra * np.sin(an) * 0.6])

def sec_verse1(c, t):
	R = c.R
	tm = t * c.spd
	t21, t25, t37, t38 = T(c, 1, 21), T(c, 1, 25), T(c, 1, 37), T(c, 1, 38)
	Pc, uu, line = column_pose(c, t)
	B0 = base_pool(c, t)
	born = sm((t - birth_times(c)) / 1.5)
	# particles already sank into the glowing base at the end of the intro
	S = B0
	pool_col = mix(TEAL, LTEAL, 0.5 + 0.5 * R[4]) * (0.55 + 0.35 * R[5])
	col_start = pool_col
	size_start = 0.005 + 0.007 * R[6] ** 2
	if t < t21 + 6.0:
		qc = sm((t - t21) / 0.8)
		Pp, cp, sp, _, _, _ = sec_intro(c, t)
		Mc = 0.5 * (Pp + B0) + np.vstack([0.4 * (R[15] - 0.5), _row(0.25), 0.4 * (R[16] - 0.5)])
		S = _bez(Pp, Mc, B0, qc)
		col_start = mix(cp, pool_col, qc)
		size_start = mix(sp, size_start, qc)
	# 00:21~00:33  the column is built from the bottom up: each particle leaves the base
	# when the rising front reaches its height and spirals up to its place on the mesh
	t31 = T(c, 1, 31)
	trise = t21 + 0.3 + uu * (t31 - t21) * 0.85 + 1.0 * R[13]
	q = sm((t - trise) / 2.0)
	M = 0.5 * (S + Pc)
	M = np.vstack([M[0] * 1.6, M[1] + 0.25, M[2] * 1.6])
	P = _bez(S, M, Pc, q)
	mesh_col = mix(TEAL, LTEAL, 0.5 * R[4]) * np.where(line, 0.85, 0.6) * (0.6 + 0.4 * R[5])
	glint = 1.0 + 0.6 * (R[17] < 0.03) * (0.5 + 0.5 * np.sin(2.5 * tm + R[18] * 6.28))
	col = mix(col_start, mesh_col * glint, q)
	size = mix(size_start, 0.004 + 0.007 * R[6] ** 2, q) * born
	# the light sinks into the base, then lifts back to the centre for the pre-chorus
	cy = -1.95
	I = 1.0 + 0.15 * fsm((t - t21) / 6.0)
	P, col, size = core(c, P, col, size, I, tm, center=(0.0, cy, 0.0))
	return P, col, size, 0.6, 0.05, 0.3


# ---------------------------------------------------------------------
#  3. 00:41-00:58  PRE-CHORUS - 감정의 축적
#     00:40 column flows down into the base -> the ring roams and spreads -> back to centre
# ---------------------------------------------------------------------
def galaxy(c, t):
	R, PH = c.R, c.PH
	tm = t * c.spd
	t41, t46, t52 = T(c, 2, 41), T(c, 2, 46), T(c, 2, 52)
	arm = np.floor(R[7] * 3)
	rr0 = 0.12 + 3.0 * R[8] ** 1.4
	sc = 1.0 - 0.25 * fsm((t - t46) / 6.0) - 0.53 * fsm((t - t52) / 6.0)
	om = lambda s: 0.35 + 0.5 * sm((s - t46) / 6.0) + 1.3 * sm((s - t52) / 6.0)
	ph = _integ(om, t41 - 4.0, t) * c.spd
	th = arm * (2 * np.pi / 3) + 2.6 * np.log(rr0 / 0.12 + 1.0) + ph * (1.4 / (0.5 + rr0)) + (R[9] - 0.5) * (0.5 + 0.1 * rr0)
	rr = rr0 * sc
	P = np.vstack([rr * np.cos(th), 0.07 * (R[10] - 0.5) * (1 + rr0) * sc, rr * np.sin(th)])
	P = P + 0.06 * np.vstack([np.sin(0.7 * tm + PH[0]), np.sin(0.6 * tm + PH[1]), np.sin(0.5 * tm + PH[2])])
	return rot_x(P, 1.05), rr0

def sec_pre1(c, t):
	# 00:40~ the column flows down into the base (top first), spinning up;
	# then the gathered ring roams freely in every direction while it spreads out,
	# and drifts back to the centre just before the chorus bursts
	R = c.R
	tm = t * c.spd
	t41, t47, t50, t52, t55 = T(c, 2, 41), T(c, 2, 47), T(c, 2, 50), T(c, 2, 52), T(c, 2, 55)
	Pv, cv, sv, _, _, _ = sec_verse1(c, t)
	_, uu, line = column_pose(c, t)
	dtt = max(t - t41, 0.0)
	Pv = rot_y(Pv, 0.035 * dtt * dtt)
	B0 = base_pool(c, t)
	# ring roaming
	wm = fsm((t - t47) / 2.5)
	home = fsm((t - t55) / 3.0)
	ox = wm * (2.0 * np.sin(0.43 * tm + 0.6) + 0.6 * np.sin(0.91 * tm)) * (1.0 - home)
	oy = (-1.95 + wm * (1.55 + 0.9 * np.sin(0.37 * tm + 1.1))) * (1.0 - home)
	oz = wm * 0.8 * np.sin(0.29 * tm + 2.0) * (1.0 - home)
	ctr = np.array([[ox], [oy], [oz]])
	spread = fsm((t - t50) / 8.0)
	local = B0 - np.array([[0.0], [-1.95], [0.0]])
	local = rot_x(local, wm * (0.4 + 0.9 * np.sin(0.33 * tm)))
	local = rot_z(local, wm * 0.6 * np.sin(0.27 * tm + 0.5))
	Br = local * (1.0 + 1.6 * spread) + ctr + c.D * (0.15 + 0.9 * R[19]) * spread
	# flowing down: top first, done by ~00:47
	tdown = t41 + 0.2 + (1.0 - uu) * (t47 - t41 - 0.2) * 0.85 + 0.6 * R[13]
	q = sm((t - tdown) / 1.6)
	M = 0.5 * (Pv + Br)
	M = np.vstack([M[0] * 1.5, M[1] + 0.2, M[2] * 1.5])
	P = _bez(Pv, M, Br, q)
	pool_col = mix(TEAL, LTEAL, 0.5 + 0.5 * R[4]) * (0.55 + 0.35 * R[5])
	glow = 1.0 + 0.3 * fsm((t - t52) / 4.0)
	col = mix(cv, pool_col * glow, q)
	size = sv * (1.0 + 0.3 * q)
	I = 1.0 + 0.6 * fsm((t - t52) / 6.0)
	P, col, size = core(c, P, col, size, I, tm, center=(float(ox), float(oy), float(oz)))
	trail = 0.65 + 0.12 * wm
	return P, col, size, trail, 0.06 + 0.1 * fsm((t - t52) / 6.0), 0.35


# ---------------------------------------------------------------------
#  4. 00:58-01:17  CHORUS - 청춘의 확장
#     radial explosion (starburst rays) -> spread fast -> waves fill the screen -> settle
# ---------------------------------------------------------------------
def sec_chorus(c, t):
	R, D = c.R, c.D
	tm = t * c.spd
	t58, t68, t74 = T(c, 3, 58), T(c, 3, 68), T(c, 3, 74)
	O, Oc, Os, _, _, _ = frozen(c, 'pre1_end', sec_pre1, t58)
	ray = R[7] < 0.78
	rid = np.floor(R[8] * 84)
	ra = _frac(np.sin(rid * 12.9898) * 43758.5453) * 2 * np.pi
	rzv = (_frac(np.sin(rid * 78.233) * 12543.17) - 0.5) * 0.7
	rdir = np.vstack([np.cos(ra), 0.72 * np.sin(ra), rzv])
	odir = c.D * np.array([[1.0], [0.72], [0.6]])
	dirv = np.where(ray[None, :], rdir, odir)
	sp = 1.2 + 5.5 * R[9] ** 1.8                      # different speeds on one ray = light streaks
	dt = max(t - t58, 0.0)
	r = sp * (1.0 - np.exp(-dt / 1.3)) + 0.06 * sp * min(dt, 10.0)
	P = O + dirv * r
	# 01:05~ the burst becomes a sea of particles filling the screen, moving like waves
	F = np.vstack([(R[14] * 2 - 1) * 5.0, (R[15] * 2 - 1) * 2.7, -2.5 + 4.5 * R[16]])
	wave = fsm((t - t68) / 3.0) * (1.0 - 0.65 * fsm((t - t74) / 3.0))
	wph = 0.9 * F[0] - 2.2 * tm + 0.4 * F[2]
	F[1] = F[1] + 0.25 * np.sin(1.1 * F[0] - 1.8 * tm + 0.3 * F[2]) + 0.6 * wave * np.sin(wph)
	F[2] = F[2] + 0.35 * wave * np.cos(0.8 * F[0] - 1.6 * tm)
	fq = sm((t - T(c, 3, 65) - 3.0 * R[13]) / 4.0)
	P = _bez(P, 0.5 * (P + F) + dirv * 0.6, F, fq)
	flash = float(np.exp(-dt / 1.5))
	burst_dim = 0.5 + 0.5 * fsm((dt - 2.0) / 5.0)       # the explosion itself is dense, so start softer
	col = mix(TEAL, LTEAL, 0.35 * R[4]) * (0.6 + 0.5 * R[5]) * np.where(ray, 1.2, 0.7) * burst_dim
	col = col * (1.0 + 0.6 * wave * fq * np.sin(wph))        # wave crests glow, so the swell reads
	col = mix(col * 0.8, LTEAL, flash * 0.15)
	size = (0.006 + 0.014 * R[6] ** 2) * (1.0 + 0.2 * flash)
	k = fsm(dt / 0.6)
	col = mix(Oc, col, k); size = mix(Os, size, k)
	# thin out: burst keeps ~55%, the 01:08~ wave sea keeps ~40%
	keep = cue_b(c, 'chorus_keep', 0.55) - cue_b(c, 'chorus_wave_cut', 0.15) * fsm((t - t68) / 3.0)
	vis = sm((keep - R[18]) / 0.05)
	hide = 1.0 - (1.0 - vis) * fsm(dt / 0.9)
	size = size * hide; col = col * hide
	P, col, size = core(c, P, col, size, 0.2 + 0.9 * flash, tm)
	trail = 0.62 + 0.24 * float(np.exp(-dt / 3.0))
	bg = 0.15 + 0.35 * float(np.exp(-dt / 6.0))
	return P, col, size, trail, bg, 1.0


# ---------------------------------------------------------------------
#  5. 01:17-01:45  VERSE 2 - 변화와 성장
#     settle -> silky streams in many directions -> waves -> one direction
# ---------------------------------------------------------------------
ST_ANG = np.array([-0.42, 0.33, 1.0, -1.05, 0.08])
ST_OFF = np.array([0.6, -0.5, -0.9, 0.2, 1.3])
ST_Z = np.array([-0.5, 0.6, -1.2, 1.0, 0.0])
ST_SGN = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
ST_A = np.array([0.5, 0.4, 0.6, 0.45, 0.35])
ST_F = np.array([0.55, 0.7, 0.45, 0.6, 0.8])
ST_W = np.array([0.55, 0.45, 0.6, 0.5, 0.4])

def streams(c, t):
	R, PH = c.R, c.PH
	tm = t * c.spd
	t77, t91, t99, t105 = T(c, 4, 77), T(c, 4, 91), T(c, 4, 99), T(c, 5, 105)
	k = np.floor(R[7] * 5).astype(int)
	cv = fsm((t - t99) / 5.0)
	# flow phase = integral of speed, so direction changes and speed-ups stay continuous
	ss = np.linspace(t77 - 2.0, max(t, t77 - 2.0 + 1e-3), 200)
	cvs = sm((ss - t99) / 5.0)
	acc = 1.0 + 2.5 * sm((ss - t105) / 5.0)        # pre-chorus 2: everything speeds up
	v = (ST_SGN[:, None] * (1 - cvs) + cvs) * acc * 0.035 * c.spd
	phk = np.sum((v[:, 1:] + v[:, :-1]) * 0.5, axis=1) * (ss[1] - ss[0])
	s = _frac(R[8] + phk[k])
	X = -5.8 + 11.6 * s
	org = fsm((t - t91) / 4.0) * (1.0 - 0.5 * cv)
	A = ST_A[k] * (1.0 + 0.8 * org)
	Y = A * np.sin(ST_F[k] * X + 0.5 * tm + k * 1.7) + org * 0.25 * np.sin(2.3 * ST_F[k] * X - 1.3 * tm + k)
	u = R[9] * 2 - 1
	b = np.where(R[10] < 0.5, np.sign(u) * (0.75 + 0.25 * np.abs(u)), u) * ST_W[k] * 0.5
	tw = 1.3 * np.sin(0.35 * X + 0.6 * tm + k)       # ribbons twist like silk
	ang = ST_ANG[k] * (1 - cv) + 0.06 * (k - 2) * cv
	off = ST_OFF[k] * (1 - cv) + 0.28 * (k - 2) * cv
	zo = ST_Z[k] * (1 - cv) + 0.2 * (k - 2) * cv
	P = rot_z(np.vstack([X, Y + b * np.cos(tw), b * np.sin(tw) + zo]), ang)
	P[0] = P[0] - np.sin(ang) * off
	P[1] = P[1] + np.cos(ang) * off
	P = P + 0.03 * np.vstack([np.sin(1.3 * tm + PH[0]), np.sin(1.1 * tm + PH[1]), np.sin(0.9 * tm + PH[2])])
	return P, k, np.abs(b) / (ST_W[k] * 0.5)

def sec_verse2(c, t):
	R = c.R
	tm = t * c.spd
	t77 = T(c, 4, 77)
	S, k, eb = streams(c, t)
	cg = fsm((t - t77) / (T(c, 5, 105) - t77))
	base = mix(mix(YGREEN, TEAL, 0.55), BTEAL, cg)       # green -> blue teal
	col = mix(base, LTEAL, 0.3 * (k % 2)) * (0.45 + 0.6 * eb ** 2) * (0.7 + 0.3 * R[5])
	size = 0.004 + 0.008 * R[6] ** 2
	if t < t77 + 7.0:
		q = sm((t - t77 - 3.5 * R[13]) / 3.0)
		Pp, cp, sp, _, _, _ = sec_chorus(c, t)
		M = 0.5 * (Pp + S) + np.vstack([_row(0.0), 0.5 * np.sin(R[14] * 6.28), _row(0.0)])
		P = _bez(Pp, M, S, q)
		col = mix(cp, col, q); size = mix(sp, size, q)
	else:
		P = S
	P, col, size = core(c, P, col, size, 0.2 * (1.0 - fsm((t - t77) / 3.0)), tm)
	return P, col, size, 0.72, 0.08, 0.4


# ---------------------------------------------------------------------
#  6. 01:45-02:04  PRE-CHORUS 2 - 감정의 재축적
#     streams speed up -> converge -> multi-layer rotating vortex -> strong centre light
# ---------------------------------------------------------------------
def cue_b(c, name, default):
	return c.cues.get(name, default) if hasattr(c, 'cues') else default

def spiral_shape(c, i, ph, tm):
	# four spiral forms the vortex flows through
	R = c.R
	u = R[8]
	jit = (R[9] - 0.5) * 0.12
	if i == 0:      # tornado: three strands climbing a cone
		s3 = np.floor(R[11] * 3)
		y = -2.0 + 4.0 * u
		r = 0.25 + 1.35 * u
		th = s3 * (2 * np.pi / 3) + 7.0 * u + 1.2 * ph
		P = np.vstack([r * np.cos(th), y, r * np.sin(th)])
	elif i == 1:    # double helix, gently leaning
		s2 = np.floor(R[11] * 2)
		y = -2.1 + 4.2 * u
		r = 0.75 + 0.15 * np.sin(2.0 * y + 0.5 * tm)
		th = s2 * np.pi + 6.5 * u + ph
		P = rot_z(np.vstack([r * np.cos(th), y, r * np.sin(th)]), 0.45 * np.sin(0.21 * tm))
	elif i == 2:    # open spiral galaxy, tilted toward the audience
		arm = np.floor(R[11] * 4)
		rr = 0.1 + 2.3 * u ** 1.3
		th = arm * (2 * np.pi / 4) + 2.4 * np.log(rr / 0.1 + 1.0) + ph * (1.2 / (0.4 + rr))
		P = rot_x(np.vstack([rr * np.cos(th), 0.05 * np.sin(3 * th + tm), rr * np.sin(th)]), 1.0)
	else:           # spherical spiral wrapping a ball
		s2 = np.floor(R[11] * 2)
		phi = np.arccos(1.0 - 2.0 * u)
		th = 12.0 * phi + ph + s2 * np.pi
		r = 1.6
		P = np.vstack([r * np.sin(phi) * np.cos(th), r * np.cos(phi), r * np.sin(phi) * np.sin(th)])
	return P + c.D * jit

def vortex(c, t):
	# a spiral that keeps changing form: tornado -> double helix -> galaxy -> spherical spiral,
	# each particle crossing over at its own moment; a faint dust halo around it
	R, PH = c.R, c.PH
	tm = t * c.spd
	t105, t110, t116, t121 = T(c, 5, 105), T(c, 5, 110), T(c, 5, 116), T(c, 5, 121)
	om = lambda s: 0.5 + 0.6 * sm((s - t110) / 6.0) + 0.6 * sm((s - t116) / 5.0)
	ph = _integ(om, t105, t) * c.spd
	seg = max((t121 - t105) / 3.0, 1.0)
	s = max(t - t105, 0.0) / seg
	i0 = int(min(np.floor(s), 3)); i1 = min(i0 + 1, 3)
	loc = (s - i0) * seg
	fb = sm((loc - (seg - 2.2) - 0.8 * R[13]) / 2.2) if i1 != i0 else np.zeros(N)
	A = spiral_shape(c, i0, ph, tm)
	B = spiral_shape(c, i1, ph, tm)
	M = 0.5 * (A + B) * 1.25
	S = _bez(A, M, B, fb)
	ca = LINE_C[:, LINE_MAP[i0][np.floor(R[11] * LINE_N[i0]).astype(int)]]
	cb_ = LINE_C[:, LINE_MAP[i1][np.floor(R[11] * LINE_N[i1]).astype(int)]]
	c.vcol = mix(ca, cb_, fb)
	grp = np.where(R[7] < 0.85, 0, 2)
	da = R[13] * 2 * np.pi + ph * 0.25
	dr = 2.2 + 1.3 * R[8]
	Du = rot_x(np.vstack([dr * np.cos(da), (R[10] - 0.5) * 1.3 + 0.2 * np.sin(da * 2 + 0.4 * tm), dr * np.sin(da)]), 0.8)
	P = np.where((grp == 0)[None, :], S, Du)
	P = P + 0.04 * np.vstack([np.sin(0.9 * tm + PH[0]), np.sin(0.8 * tm + PH[1]), np.sin(0.7 * tm + PH[2])])
	sc = 1.0 - 0.45 * fsm((t - t121) / 3.0)
	rl = np.where(grp == 0, 0.3 + 2.0 * np.abs(R[8] - 0.5), dr)
	return P * sc, grp, rl

def sec_pre2(c, t):
	R = c.R
	tm = t * c.spd
	t110, t116, t121 = T(c, 5, 110), T(c, 5, 116), T(c, 5, 121)
	V, l, rl = vortex(c, t)
	glow = fsm((t - t121) / 3.0)
	inner = np.clip(1.0 - rl / 2.4, 0.0, 1.0)
	# each spiral line has its own colour; at 02:01~ they fuse into one light
	linec = mix(c.vcol, LTEAL, 0.85 * glow)
	col = np.where((l == 0)[None, :], linec, mix(BTEAL, TEAL, inner)) * (0.55 + 0.45 * R[5]) * (0.8 + 0.3 * fsm((t - t110) / 8.0))
	col = np.where((l == 1)[None, :], mix(col, LTEAL, 0.3) * 0.9, col)           # smoke ring
	col = np.where((l == 2)[None, :], col * 0.35, col)                            # dust
	col = mix(col, LTEAL * 0.9, glow * inner ** 2) * (1.0 - 0.4 * inner ** 3)     # dense centre stays soft
	col = col * cue_b(c, 'pre2_bright', 0.6)
	size = (0.004 + 0.008 * R[6] ** 2) * (1.0 + 0.2 * fsm((t - t116) / 5.0))
	size = np.where(l == 2, size * 1.8, size)
	if t < t110 + 6.5:
		q = sm((t - t110 - 3.0 * R[13]) / 3.5)
		Pp, cp, sp, _, _, _ = sec_verse2(c, t)
		M = rot_z(0.5 * (Pp + V) * 0.55, 0.9)            # spiral inward
		P = _bez(Pp, M, V, q)
		col = mix(cp, col, q); size = mix(sp, size, q)
	else:
		P = V
	P, col, size = core(c, P, col, size, 0.3 + 0.6 * glow, tm)
	trail = 0.72 + 0.06 * fsm((t - t116) / 5.0)
	bg = 0.08 + 0.08 * fsm((t - t110) / 10.0)
	return P, col, size, trail, bg, 0.6


# ---------------------------------------------------------------------
#  7. 02:04-02:23  BRIDGE - 시간과 회상
#     speed drops sharply -> some particles stop in mid-air -> overlapping echoes
#     -> a small light returns to the centre
# ---------------------------------------------------------------------
def _bdrift(tau, ph, amp2, B):
	# small personal wander + a shared slow current (phase from position B), so
	# neighbours glide together and their afterimages read as soft streaks
	return (0.08 * np.vstack([np.sin(0.15 * tau + ph[0]), np.sin(0.12 * tau + ph[1]), np.sin(0.10 * tau + ph[2])])
			+ amp2 * np.vstack([0.7 * np.sin(0.32 * tau + 0.55 * B[1] + 0.3 * B[2]),
								0.35 * np.sin(0.26 * tau + 0.45 * B[0] + 0.2 * ph[1]),
								0.3 * np.sin(0.2 * tau + 0.4 * B[0] + ph[2])]))

def sec_bridge(c, t):
	R, PH = c.R, c.PH
	tm = t * c.spd
	t124, t129, t134, t139 = T(c, 6, 124), T(c, 6, 129), T(c, 6, 134), T(c, 6, 139)
	te = t124 + 1.0 * (1.0 - np.exp(-max(t - t124, 0.0) / 1.0))      # the vortex brakes to a stop
	V, _, _ = vortex(c, te)
	Bh = np.vstack([(R[14] * 2 - 1) * 4.4, (R[15] * 2 - 1) * 2.4, -3.5 + 5.0 * R[16]])
	idx = np.arange(N)
	freeze = (R[17] < 0.08) & (idx >= 60)            # only a few particles hang still in the air
	tp = np.where(freeze & (t > t129), t129 + 0.6 * (1.0 - np.exp(-(t - t129) / 0.6)), t)
	q = 1.0 - np.exp(-np.maximum(tp - t124, 0.0) / (1.6 + 1.4 * R[13]))
	P = mix(V, Bh, q)
	tpm = tp * c.spd
	a1 = fsm((t - t124) / 3.0)
	a2 = fsm((t - T(c, 6, 126)) / 4.0) * (1.0 - 0.3 * fsm((t - t139) / 3.0))
	amp2 = 2.0 * a2 * (~freeze)                       # slow, wide drift so the afterimages separate
	P = P + a1 * _bdrift(tpm, PH, amp2, Bh)
	dim = 0.8 - 0.15 * fsm((t - t124) / 5.0) - 0.1 * fsm((t - t139) / 4.0)
	big = R[20] < 0.08
	col = mix(BTEAL, TEAL, R[4]) * (0.5 + 0.5 * R[5]) * dim
	col = np.where(big[None, :], col * 0.15, col)
	size = np.where(big, 0.02 + 0.03 * R[15], 0.004 + 0.008 * R[6] ** 2)
	_, cp, sp, _, _, _ = frozen(c, 'pre2_end', sec_pre2, t124)
	k0 = fsm((t - t124) / 3.0)
	col = mix(cp, col, k0); size = mix(sp, size, k0)
	# afterimages: most particles become a chain of 6 ghosts following a leader
	# 0.35 s apart, each one fainter -> a multi-exposure comet trail
	CH = 6
	echo = (R[18] < 0.7) & ~freeze & (idx >= 60) & ~big
	leaders = np.nonzero(~echo & ~freeze & (idx >= 60) & ~big)[0]
	er = np.cumsum(echo) - 1
	m = er % CH
	li = leaders[(er // CH) % len(leaders)]
	j = np.where(echo, li, idx)
	lag = 0.55 * (m + 1) * c.spd
	Pe = P[:, j] - a1 * _bdrift(tpm[j], PH[:, j], amp2[j], Bh[:, j]) + a1 * _bdrift(tpm[j] - lag, PH[:, j], amp2[j], Bh[:, j])
	fade = np.array([0.55, 0.42, 0.32, 0.24, 0.17, 0.11])[m]
	e = fsm((t - T(c, 6, 125.5)) / 3.0)
	head = np.zeros(N, dtype=bool); head[li[echo]] = True        # leaders that own a trail glow a bit more
	col = np.where(head[None, :], col * (1.0 + 0.5 * e), col)
	size = np.where(head, size * (1.0 + 0.25 * e), size)
	P = np.where(echo[None, :], mix(P, Pe, e), P)
	col = np.where(echo[None, :], mix(col, col[:, j] * fade, e), col)
	size = np.where(echo, mix(size, size[j] * (0.7 + 0.3 * fade), e), size)
	I = 1.3 * float(np.exp(-max(t - t124, 0.0) / 0.8)) + 0.5 * fsm((t - t139) / 3.0)
	P, col, size = core(c, P, col, size, I, tm)
	trail = 0.72 + 0.23 * fsm((t - t124) / 4.0)      # long feedback trails for the whole bridge (max 0.95)
	return P, col, size, trail, 0.05, 0.1


# ---------------------------------------------------------------------
#  8. 02:23-03:07  FINAL CHORUS - 영원한 봄
#     02:23-02:42 the centre light gives birth to the leaves one by one (24 petals,
#     outer ring first, each drawn from base to tip and unfolding) -> 02:42 lotus
#     complete -> fills the screen -> one great living flower -> brightest teal
# ---------------------------------------------------------------------
FL_NP = np.array([10, 8, 6])
FL_L = np.array([2.0, 1.65, 1.15])
FL_E = np.array([0.22, 0.62, 1.0])
FL_W = np.array([0.62, 0.55, 0.45])
FL_OFF = np.array([0.0, np.pi / 8, np.pi / 6])
FL_CURL = np.array([0.35, 0.45, 0.5])
FL_TILT = 0.8

def spin(c, t):
	t187 = T(c, 8, 187)
	om = lambda s: 0.08 + 0.0 * s - 0.06 * sm((s - t187) / 5.0)
	return _integ(om, T(c, 7, 143), t) * c.spd

def flower(c, t, energy):
	R = c.R
	tm = t * c.spd
	g = np.select([R[7] < 0.40, R[7] < 0.70, R[7] < 0.88, R[7] < 0.93], [0, 1, 2, 3], 4)
	gl = np.minimum(g, 2)
	npet = FL_NP[gl]
	pk = np.floor(R[8] * npet)
	sp_ = spin(c, t)
	phi = FL_OFF[gl] + pk * 2 * np.pi / npet + sp_
	# each leaf has its own birth time: outer ring (10) -> middle (8) -> inner (6), going round
	order = np.where(gl == 0, pk, np.where(gl == 1, 10 + pk, 18 + pk))
	tb = c.b[7] + (0.5 + order * (15.0 / 23.0)) * (c.b[8] - c.b[7]) / (PLAN[8] - PLAN[7])
	op_ = sm((t - tb - 0.6) / 2.5)                    # leaf opens out to its layer angle
	unf = 0.55 + 0.45 * sm((t - tb) / 2.0)            # and unfurls to full length
	# 03:08~03:20 ending: leaves fold back up one by one (last born first) and vanish
	f0, f1 = T(c, 8, 188), T(c, 8, 200)
	tf = f0 + (23.0 - order) / 23.0 * (f1 - f0 - 2.0)
	fp = sm((t - tf) / 2.2)
	op_ = op_ * (1.0 - fp)
	unf = unf * (1.0 - 0.45 * fp)
	s = R[9] ** 0.8
	u = R[10] * 2 - 1
	w = np.where(R[11] < 0.55, np.sign(u) * (0.82 + 0.18 * np.abs(u)), u)    # bright petal outlines
	rib = R[12] < 0.08
	w = np.where(rib, 0.0, w)
	hw = FL_W[gl] * np.sin(np.pi * s ** 0.85) ** 0.9 * (0.7 + 0.3 * unf)
	el = FL_E[gl] * op_ + 1.35 * (1 - op_) + energy * 0.08 * np.sin(1.1 * tm + 2 * phi)
	ang = el + 0.5 * FL_CURL[gl] * s
	Lp = FL_L[gl] * unf
	r = Lp * s * np.cos(ang)
	up = Lp * s * np.sin(ang) + 0.10 * Lp * w * w * s
	lat = w * hw
	P = np.vstack([r * np.cos(phi) - lat * np.sin(phi), up, r * np.sin(phi) + lat * np.cos(phi)])
	P = np.where((g == 3)[None, :], c.BL * 0.22 + np.array([[0.0], [0.12], [0.0]]), P)
	sa = R[13] * 2 * np.pi + 0.25 * tm * (0.4 + energy) + sp_
	srad = 2.2 + 0.9 * R[14]
	SPK = np.vstack([srad * np.cos(sa), 0.35 * np.sin(2 * sa + 0.5 * tm) + 0.3 * (R[15] - 0.5), srad * np.sin(sa)])
	P = np.where((g == 4)[None, :], SPK, P)
	bri = 0.35 + 0.6 * np.abs(w) ** 3 + 0.2 * (1 - s) ** 3 + np.where(rib, 0.2, 0.0)
	# a soft flash when a leaf finishes forming
	flash = sm((t - tb - 1.6) / 0.4) * np.exp(-np.maximum(t - tb - 2.0, 0.0) / 0.9)
	bri = bri * (1.0 + 0.6 * flash)
	# cream-yellow at the base -> soft pink -> deep pink at the tip (outer ring stays paler)
	pet = mix(LPINK, PINK, np.where(gl == 0, 0.55, 0.85) * s ** 1.2)
	col = mix(CREAM, pet, sm((s - 0.05) / 0.45)) * bri * 0.75
	col = np.where((g == 3)[None, :], GOLD * (0.7 + 0.3 * R[5]), col)
	col = np.where((g == 4)[None, :], mix(LEAF, YGREEN, R[16]) * (0.6 + 0.6 * R[5]), col)
	size = np.where(g == 4, 0.008 + 0.012 * R[6], 0.005 + 0.01 * R[6] ** 2)
	# when each particle leaves the centre light: leaf particles base -> tip,
	# then the seed pod, then the sparkles that circle the finished lotus
	te = tb + 0.7 * s
	te = np.where(g == 3, T(c, 7, 157) + 3.0 * R[17], te)
	te = np.where(g == 4, T(c, 7, 159) + 2.5 * R[17], te)
	tfg = np.where(g == 3, f1 - 0.5 + 1.5 * R[17], np.where(g == 4, f0 + 3.0 * R[17], tf))
	fpg = sm((t - tfg) / 2.2)
	van = sm((t - tfg - 1.4) / 1.2)
	col = col * (1.0 - 0.4 * fpg)
	size = size * (1.0 - van)
	return P, g, col, size, te

def sec_final(c, t, calm=0.0):
	R = c.R
	tm = t * c.spd
	t143, t162, t167, t176, t183 = (T(c, 7, x) for x in (143, 162, 167, 176, 183))
	energy = (0.3 + 0.7 * fsm((t - t176) / 3.0)) * (1.0 - calm)
	grow = (0.8 + 0.25 * fsm((t - t162) / 5.0) + 0.55 * fsm((t - t167) / 9.0)) * (1.0 + 0.03 * energy * np.sin(1.3 * tm))
	Fl, g, col, size, te = flower(c, t, energy)
	P = rot_x(Fl * grow, FL_TILT) + np.array([[0.0], [-0.45], [0.0]])
	cen = (0.0, -0.45 + 0.12 * grow * np.cos(FL_TILT), 0.12 * grow * np.sin(FL_TILT))
	peak = fsm((t - t183) / 3.0) * (1.0 - calm)
	bright = (0.85 + 0.25 * fsm((t - t162) / 5.0)) * (1.0 + 0.4 * peak) * (1.0 - 0.35 * calm)
	col = mix(col, LPINK, 0.25 * peak) * bright
	# each particle is born from the centre light and flies out on a curve to its leaf
	qe = sm((t - te) / 1.6)
	C0 = np.array(cen).reshape(3, 1)
	M = rot_z(0.5 * (C0 + P), 0.7 * (R[18] - 0.5)) + np.array([[0.0], [0.35], [0.0]])
	P = _bez(C0, M, P, qe)
	size = size * sm((t - te) / 0.6)
	if t < t162:
		# particles that are not born yet still drift as bridge memories, fading out
		Pb, cb, sb, _, _, _ = sec_bridge(c, t)
		before = (t < te)
		out = 1.0 - sm((t - (te - 1.0)) / 1.0)
		P = np.where(before[None, :], Pb, P)
		col = np.where(before[None, :], cb, col)
		size = np.where(before, sb * out, size)
	I = 0.55 + 0.35 * fsm((t - t143) / 3.0) - 0.2 * fsm((t - t162) / 3.0) + 0.4 * peak
	P, col, size = core(c, P, col, size, I, tm, center=cen, tint=CREAM, halo=GOLD)
	trail = 0.7 + 0.1 * fsm((t - t176) / 4.0)
	bg = 0.1 + 0.2 * fsm((t - t162) / 9.0) + 0.25 * peak
	return P, col, size, trail, bg, 0.8 * (1.0 - calm)


# ---------------------------------------------------------------------
#  9. 03:07-03:26  OUTRO - 새로운 시작
#     lotus calms -> leaves fold back one by one and vanish -> last light -> dark
# ---------------------------------------------------------------------
def sec_outro(c, t):
	# the lotus calms, then its leaves fold back up one by one and disappear;
	# the last small light at its heart fades to dark
	tm = t * c.spd
	t202 = T(c, 8, 202)
	calm = fsm((t - T(c, 8, 187)) / 5.0)
	P, col, size, trail, bg, _ = sec_final(c, t, calm)
	cen = (0.0, -0.45 + 0.12 * 1.6 * np.cos(FL_TILT), 0.12 * 1.6 * np.sin(FL_TILT))
	I = (0.9 + 0.3 * fsm((t - T(c, 8, 196)) / 4.0)) * (1.0 - fsm((t - t202) / 3.5))
	P, col, size = core(c, P, col, size, I, tm, center=cen, tint=CREAM, halo=GOLD)
	trail = 0.72 - 0.1 * fsm((t - T(c, 8, 197)) / 5.0)
	bg = bg * (1.0 - fsm((t - T(c, 8, 192)) / 8.0))
	return P, col, size, trail, bg, 0.3 * (1.0 - calm)


SECS = (sec_intro, sec_verse1, sec_pre1, sec_chorus, sec_verse2, sec_pre2, sec_bridge, sec_final, sec_outro)

def section_at(c, t):
	i = 0
	for k in range(1, 9):
		if t >= c.b[k]:
			i = k
	return i


# ---------------------------------------------------------------------
#  cook
# ---------------------------------------------------------------------
def read_cues():
	d = {}
	tb = op('cues')
	for r in tb.rows()[1:]:
		try:
			d[r[0].val] = float(r[1].val)
		except Exception:
			pass
	return d

def init(st):
	rng = np.random.default_rng(11)
	st['R'] = rng.random((NR, N))
	d = rng.normal(size=(3, N)); d /= np.linalg.norm(d, axis=0)
	st['D'] = d
	d2 = rng.normal(size=(3, N)); d2 /= np.linalg.norm(d2, axis=0)
	st['BL'] = d2 * rng.random(N) ** (1 / 3)
	st['PH'] = rng.random((3, N)) * 2 * np.pi
	st['cache'] = {}
	st['prev'] = None; st['prev_t'] = None
	st['ver'] = VER

def band_levels(st, inp, cues):
	# live band input -> auto-gain (AGC): levels are measured against the recent loudest
	# moment, so a very loud rehearsal room still gives 0..1 instead of being pinned at max
	now = absTime.seconds
	dt = min(max(now - st.get('a_now', now), 0.0), 0.2)
	st['a_now'] = now
	raw = np.zeros(3)
	if inp is not None:
		for k in range(min(3, inp.numChans)):
			raw[k] = inp[k][0]
	raw = np.clip(np.nan_to_num(raw) * cues.get('input_gain', 1.0), 0.0, 1e3)
	pk = st.get('a_pk'); avg = st.get('a_avg')
	if pk is None:
		pk = np.full(3, 0.02); avg = np.zeros(3)
	floor = cues.get('agc_floor', 0.02)                       # silence / room hum never gets boosted
	pk = np.maximum(np.maximum(raw, pk * np.exp(-dt / cues.get('agc_release', 8.0))), floor)
	nrm = raw / pk
	g = cues.get('noise_gate', 0.08)
	nrm = np.clip((nrm - g) / (1.0 - g), 0.0, 1.0)
	avg = avg + (nrm - avg) * (1.0 - np.exp(-dt / 1.5))
	hit = np.clip((nrm - avg) * 2.5, 0.0, 1.0)                # sudden hits (kick, strum) above the running level
	st['a_pk'] = pk; st['a_avg'] = avg
	m = op('band_meter')
	if m is not None:
		m.clear()
		m.appendRow(['band', 'level', 'hit', 'peak'])
		for k, nm in enumerate(('full', 'low', 'high')):
			m.appendRow([nm, round(float(nrm[k]), 3), round(float(hit[k]), 3), round(float(pk[k]), 4)])
	return nrm, hit

def band_deform(c, P, nrm, hit, sr):
	# shape reacts to the band: bass hits swell the form, overall loudness sends ripples
	# outward through it, cymbals / high end make it shimmer
	if sr <= 0:
		return P
	now = absTime.seconds
	cen = P[:, 60:].mean(axis=1, keepdims=True)
	v = P - cen
	dist = np.maximum(np.linalg.norm(v, axis=0), 1e-4)
	pulse = 1.0 + 0.18 * sr * (0.7 * hit[1] + 0.3 * nrm[1])
	ripple = 0.10 * sr * nrm[0] * np.sin(2.5 * dist - 6.0 * now)
	Q = cen + v * pulse + (v / dist) * ripple + c.D * (0.06 * sr * nrm[2]) * np.sin(13.0 * now + c.PH[0])
	Q[:, :60] = P[:, :60]
	return Q

def onCook(scriptOp):
	st = scriptOp.storage
	if st.get('ver') != VER:
		init(st)
	cues = read_cues()
	info = scriptOp.inputs[2]
	t = info['sample'][0] / max(info['sample_rate'][0], 1)
	pv = cues.get('preview_time', -1.0)
	if pv >= 0:
		t = pv
	bnd = scriptOp.inputs[3] if len(scriptOp.inputs) > 3 else None
	nrm, hit = band_levels(st, bnd, cues)
	lvl = float(np.clip(0.6 * nrm[0] + 0.6 * hit[0], 0.0, 1.2))
	c = make_ctx(st, cues)
	if len(st['cache']) > 40:
		st['cache'] = {}

	P, col, size, trail, bg, aud = SECS[section_at(c, t)](c, t)
	P = band_deform(c, P, nrm, hit, cues.get('shape_react', 1.0) * max(aud, 0.4) * cues.get('audio_react', 1.0))

	# ---- user controls + music reaction (brightness / size, inside each section) ----
	ar = cues.get('audio_react', 1.0) * aud
	size = np.asarray(size, dtype=float) * cues.get('size_mult', 1.0) * (1.0 + 0.7 * ar * lvl)
	col = col * cues.get('brightness', 1.0) * (1.0 + 0.4 * ar * lvl)
	# size variety: 22% tiny, 68% normal, 10% large (large ones a little dimmer)
	cls = c.R[25]
	vary = cues.get('size_variety', 1.0)
	smul = np.where(cls < 0.22, 0.55, np.where(cls < 0.9, 1.0, 1.9))
	smul[:60] = 1.0
	size = size * (1.0 + (smul - 1.0) * vary)
	col = col * np.where((cls >= 0.9) & (np.arange(N) >= 60), 1.0 - 0.35 * vary, 1.0)
	# soft highlight knee: very bright particles are compressed so dense spots don't blow out
	knee = cues.get('highlight_knee', 0.6)
	col = np.where(col > knee, knee + (col - knee) * 0.35, col)
	# density limiter: particles stacking up in one screen area are dimmed, so cores,
	# bursts and the flower centre glow instead of burning to white
	dl = cues.get('density_limit', 4.0)
	if dl > 0:
		zz = np.maximum(12.0 - P[2], 0.5)
		gx = np.clip(((P[0] / zz + 0.33) / 0.66 * 96).astype(int), 0, 95)
		gy = np.clip(((P[1] / zz + 0.19) / 0.38 * 54).astype(int), 0, 53)
		wgt = (size > 1e-4) * np.clip(col.mean(axis=0), 0.0, 2.0) * np.clip(size / 0.008, 0.5, 4.0)
		Hm = np.bincount(gy * 96 + gx, weights=wgt, minlength=54 * 96).reshape(54, 96)
		Hp = np.pad(Hm, 1, mode='edge')
		Hb = sum(Hp[1 + dy:55 + dy, 1 + dx:97 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0
		f = np.clip(dl / np.maximum(Hb[gy, gx], 1e-6), 0.0, 1.0) ** 0.6
		f[0] = max(f[0], 0.6)
		col = col * f
	keep = c.R[23] <= cues.get('particle_amount', 1.0)
	keep[:60] = True
	size = size * keep
	trail = min(trail * cues.get('trail_mult', 1.0), 0.95)

	# ---- smoothing in screen space (skips particles that jump far) ----
	tau = cues.get('smooth', 0.12)
	pt = st.get('prev_t')
	if pt is not None and st.get('prev') is not None and 0.0 < (t - pt) < 0.5:
		dt = t - pt
		if tau > 0:
			a = 1.0 - np.exp(-dt / tau)
			jump = np.linalg.norm(P - st['prev'], axis=0) > 2.5
			P = np.where(jump[None, :], P, st['prev'] + (P - st['prev']) * a)
			size = st['prevs'] + (size - st['prevs']) * a
		ag = 1.0 - np.exp(-dt / 0.5)
		trail = st['ptrail'] + (trail - st['ptrail']) * ag
		bg = st['pbg'] + (bg - st['pbg']) * ag
	elif pt is not None and t == pt and st.get('prev') is not None:
		P, size, trail, bg = st['prev'], st['prevs'], st['ptrail'], st['pbg']
	st['prev'] = P.copy(); st['prevs'] = np.array(size).copy(); st['prev_t'] = t
	st['ptrail'] = trail; st['pbg'] = bg

	# ---- screen -> world: undo particles_geo rotation (rotate order xyz) ----
	g = op('particles_geo')
	rx, ry, rz = (float(np.radians(getattr(g.par, n).eval())) for n in ('rx', 'ry', 'rz'))
	W = rot_x(rot_y(rot_z(P, -rz), -ry), -rx)

	# ---- shapes: mostly circles, a few 4-point sparkles and 5-point stars ----
	# stars are drawn by star4_geo / star5_geo, which are not rotated, so they take
	# the screen-space position (sx sy sz) and always face the camera
	idx = np.arange(N)
	sa = cues.get('star_amount', 1.0)
	sh = c.R[24]
	st4 = (sh < 0.07 * sa) & (idx >= 60)
	st5 = (sh >= 0.07 * sa) & (sh < 0.10 * sa) & (idx >= 60)
	star = st4 | st5
	twk = 1.0 + 0.3 * np.sin(3.0 * t + c.R[26] * 6.28)
	ssz = np.asarray(size) * 2.6 * twk
	srot = c.R[26] * 360.0 + t * (c.R[27] - 0.5) * 60.0

	out = (
		('tx', W[0]), ('ty', W[1]), ('tz', W[2]),
		('scale', np.where(star, 0.0, size)),
		('sx', P[0]), ('sy', P[1]), ('sz', P[2]),
		('star4', np.where(st4, ssz, 0.0)), ('star5', np.where(st5, ssz, 0.0)), ('srot', srot),
		('cr', col[0]), ('cg', col[1]), ('cb', col[2]),
		('reveal', np.zeros(N)), ('trail', np.full(N, float(trail))),
		('green', np.full(N, float(bg))), ('songtime', np.full(N, float(t))),
	)
	scriptOp.clear()
	scriptOp.numSamples = N
	for nm, arr in out:
		ch = scriptOp.appendChan(nm)
		try:
			ch.copyNumpyArray(np.ascontiguousarray(arr, dtype=np.float32))   # fast path
		except Exception:
			ch.vals = np.asarray(arr, dtype=float).tolist()
	return
