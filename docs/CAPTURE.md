# Capture: what holds a socket when a plug pushes on it

A USB-C plug goes in at up to 20 N, comes out at up to 20 N and gets levered
sideways (connectors.py has the numbers). Each of those forces reaches the
socket and then goes one of two places. It can go into **a face**, meaning
material of some part standing right against the socket on the side the force
pushes toward. That path is plastic in compression, it is stiff, and the
optimizer can design it. Otherwise it goes into **the socket's legs**: the
solder joints and shell tabs, then the board, then whatever holds the board.
Pads lifting off a board under repeated plug forces are the classic USB-C
failure.

Whether a part *can* have a face on a side of the socket is decided by how the
product goes together, not by taste. Take the parts apart in reverse order.
When part X leaves the socket moving along `u`, a face of X on the side `d`
that a force pushes the socket toward is:

- **seated** if `u . d > 0`. The face moves away as X comes off, so it can be
  drawn line-to-line: an end stop, or a lid that closes down onto the socket;
- **press** if `u . d` is about 0. The face slides along the socket on the way
  in, so it needs a fit with no play (crush ribs, a transition fit). A
  clamshell's front and rear shoulders are this kind;
- **impossible** if `u . d < 0`. The face would stand in the socket's way in.

For the part the socket goes into, `u` is minus the socket's own way out. So a
socket slid in along its own axis, from behind toward its mouth, can never have
a face of that part behind it. The push-in drives it back the way it came, and
by construction nothing is there. Only a part that goes on later (a cover, a
flap, the other half) can put a face there, and that part has to be held too.
It can bear on the ground part by the same rule, or be held by its joints:
screws hold with no play, and snaps hold with their clearance.

That is why a designer clamshells a USB-C socket instead of sliding it in.
Dropped in across its axis, the half it lands in can stand right behind it and
right in front of it (press faces), and the other half closes on top (seated).
Every plug force then has a face.

A force counts as captured when the play along the chain (socket to part, part
to ground) is no more than the connector's `maxShift` (0.1 mm by default). Then
the face takes the force before the legs do. Pulling the plug out has no face
in most products, because the socket's whole front is the plug's way. The plan
reports that force as the legs' to carry in any assembly (`ok: null`) and asks
for the datasheet's rating (`retention`).

## Where it is used

- **split** (docs/SHELLS.md): a keep-out with `connector: {type, out, wide?}`
  is a socket. The search adds a cut through each socket along its plug axis
  (a clamshell) and always checks it. A cut that leaves a plug force on the
  solder joints ranks behind every cut that does not, whatever its seam. Each
  face the plan gives to a half is drawn as a slab that follows the socket on
  that side (`capture.bearing_pad`). It is preserved in that half, loaded with
  the plug force, and its travel is held to `maxShift`, so the optimizer ties it
  into the shell. The report's `capture` gives every force: who bears it, the
  kind of face, the play, and why. `split.capture: false` turns it off;
  `pressPlay` charges each press fit with expected play.
  A press face that the socket slides past stands off by the play it goes in
  with, and crush ribs on it take that play up (below).
- **enclosure**: `loads.connector` marks the socket's keep-out, so a split
  enclosure gets all of the above. `retention` passes the datasheet rating
  through.
- **Any study or agent**: `capture.plan(loads, socket_leave, parts, ground)`
  for one way of assembling, `choose_way_in` to rank the socket's ways in, and
  `measure` for the real gaps on drawn or delivered meshes, with the play
  chain and the bearing stress.

## Crush ribs

A side the socket slides past on its way in cannot have a face against it: the half prints to a few tenths of a millimetre, and the legs may move
0.1. Moulded parts take such play up with crush ribs, thin enough to be pressed flat as the part goes in
([Protolabs](https://www.protolabs.com/resources/design-tips/adding-crush-ribs-to-molded-parts/)). That page gives the form and no interference, so
`capture.crush_ribs` works it out from the sizes:

![a sensor puck's port: no face before, a rib on each side, and the socket between them](images/interiors/crush-ribs-2jan.png)

- **How long.** A post yields at one load however far it is pressed, so each rib is as thin as the process forms a detail (0.3 mm by SLS, 0.8 by FDM)
  and just long enough to carry the push at yield: 1.35 mm for 20 N in PA12.
- **Loose end.** The rib stands as far off as the process's band and the socket's place on its board allow. Its whole length has to bear by the time
  the board meets its own stop, or the legs take the rest. That says how far the crest is drawn past the socket's side, and where the board has
  more play than the sizes can be off, it may stop short of it.
- **Tight end.** The same sizes the other way, and the walls closing in as printed, give how far it is pressed going in, at most half of the post.
  That gives the squeeze on the socket, and friction the push to seat the board. Past 71 N, the low end of what a thumb gives, the sizes are taken by
  root sum square in place of all at their limits; past it again, no rib is drawn and the report says so.

The flanks and the ramps the socket meets lie at 45 degrees, so they print without support. The study's keep-outs name the ribs in `crushes`: the
socket's body and its way in leave them uncut, the strength check has them in place, and `loadpath interior` reads the seat against the face behind
them and that they are still there. The report gives the share of each push the legs still take, as drawn and with every size at its limit. Nothing here
has been printed.

## Touch-Mic

The rebuilt Touch-Mic body ((working files, not in this repo)):

- **As built**, the board slides forward into the port. The body cannot stand
  behind the socket, so the push-in can only be held by a block on the flap
  behind the socket, with two press fits in series. Measured, nothing is within
  2 mm behind the socket, and the body is 0.17 to 0.22 mm off its other sides.
  Every plug force goes to the solder joints first.
- **Dropped in from below with the flap closing under it**, the body itself
  takes the push-in (press), the top (seated) and both sides. The flap takes
  the downward lever, provided the flap is itself held on with no play (screws
  or glue). With nothing holding the flap, that 8 N is back on the legs.
