"""Circuit schematics for the report (schemdraw)."""
import os
import matplotlib
matplotlib.use("Agg")
import schemdraw
import schemdraw.elements as elm

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")
schemdraw.config(fontsize=17, font="Liberation Serif")


def follower(d, op):
    """Unity-gain feedback: inverting input routed above the op-amp to the output."""
    d.add(elm.Line().at(op.in1).up(1.0))
    d.add(elm.Line().right().tox(op.out[0] + 0.5))
    d.add(elm.Line().down().toy(op.out))
    d.add(elm.Line().left().tox(op.out))


def sk_stage(d, r1, r2, c1, c2, label):
    """Unity-gain Sallen-Key low-pass stage starting at current position; returns output point."""
    start = d.here
    R1 = d.add(elm.Resistor().right().label(r1, loc="top"))
    n1 = d.add(elm.Dot())
    R2 = d.add(elm.Resistor().right().label(r2, loc="top"))
    n2 = d.add(elm.Dot())
    d.add(elm.Capacitor().down().label(c2, loc="bottom"))
    d.add(elm.Ground())
    op = d.add(elm.Opamp(leads=True).anchor("in2").at(n2.center).right())
    follower(d, op)
    out = d.add(elm.Dot().at((op.out[0] + 0.5, op.out[1])))
    # feedback capacitor from n1 up and over to output
    d.add(elm.Line().at(n1.center).up(3.3))
    d.add(elm.Capacitor().right().tox(op.out[0] + 0.5).label(c1, loc="top"))
    d.add(elm.Line().down().toy(op.out))
    d.add(elm.Label().at((n2.center[0] + 0.8, n2.center[1] - 3.9)).label(label))
    d.move_from(op.out, dx=0.5, dy=0)
    return out


with schemdraw.Drawing(show=False) as d:
    d.config(unit=2.6)
    # first row: stages 1 and 2
    d.add(elm.Ground())
    d.add(elm.SourceSin().up().label("$v_{in}$", loc="top", ofst=0.3))
    d.add(elm.Resistor().right().label("10 kΩ", loc="top"))
    a = d.add(elm.Dot())
    d.add(elm.Capacitor().down().label("795.8 pF", loc="bottom"))
    d.add(elm.Ground())
    op0 = d.add(elm.Opamp(leads=True).anchor("in2").at(a.center).right())
    follower(d, op0)
    d.add(elm.Label().at((a.center[0] + 0.6, a.center[1] - 3.9)).label("Stage 1: 1st order"))
    d.move_from(op0.out)
    sk_stage(d, "10 kΩ", "10 kΩ", "983.6 pF", "643.8 pF", "Stage 2: Q = 0.618")
    d.add(elm.Line().right(0.8))
    d.add(elm.Dot(open=True).label("A", loc="right"))
    # second row: stage 3, continued from node A
    d.here = (4.0, -8.5)
    d.add(elm.Dot(open=True).label("A", loc="left"))
    d.add(elm.Line().right(0.5))
    sk_stage(d, "10 kΩ", "10 kΩ", "2575 pF", "245.9 pF", "Stage 3: Q = 1.618")
    d.add(elm.Line().right(0.8))
    d.add(elm.Dot(open=True).label("$v_{out}$", loc="right"))
    d.save(os.path.join(FIG, "sch_aaf.png"), dpi=200)

with schemdraw.Drawing(show=False) as d:
    d.config(unit=2.9)
    d.add(elm.Ground())
    src = d.add(elm.SourceSin().up().label("$v_{in}$", loc="top", ofst=0.3))
    buf = d.add(elm.Opamp(leads=True).anchor("in2").at(src.end).right())
    follower(d, buf)
    d.move_from(buf.out, dx=0.5)
    d.add(elm.Resistor().right().label("$R_S$\n10 Ω", loc="top"))
    sw = d.add(elm.Switch().right().label("S1\n$R_{on}$ = 50 Ω", loc="bottom", ofst=0.4))
    h = d.add(elm.Dot())
    d.add(elm.Capacitor().down().label("$C_H$\n1 nF", loc="bottom"))
    d.add(elm.Ground())
    ob = d.add(elm.Opamp(leads=True).anchor("in2").at(h.center).right())
    follower(d, ob)
    d.move_from(ob.out, dx=0.5)
    d.add(elm.Line().right(1))
    d.add(elm.Dot(open=True).label("$v_{S/H}$", loc="right"))
    d.save(os.path.join(FIG, "sch_sh.png"), dpi=200)
print("ok")