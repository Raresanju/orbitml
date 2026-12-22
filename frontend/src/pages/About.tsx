export default function About() {
  return (
    <div className="page">
      <h1>How it works</h1>
      <div className="prose">
        <p>
          orbitml screens the public satellite catalog for close approaches, estimates the probability that each one is a
          collision, and studies whether machine learning can forecast how that risk evolves. Every stage is tested against an
          independent reference.
        </p>

        <h2>1 · Catalog</h2>
        <p>
          About 20,000 objects come from CelesTrak: all active satellites plus the four largest debris clouds (Fengyun-1C,
          Cosmos 2251, Iridium 33, Cosmos 1408). Element sets are loaded directly into SGP4 from their OMM fields, keeping
          the drag term. Object size comes from the SATCAT radar cross-section, falling back to a per-type default.
        </p>

        <h2>2 · Exhaustive screening</h2>
        <p>
          The catalog is propagated on a 60 s grid. If two objects pass within <code>D</code> km of each other, then at the
          nearest grid point they are at most <code>D + v_rel·Δt/2</code> apart. A KD-tree search with that radius therefore
          cannot miss an encounter. Candidates go through a straight-line closest-approach filter (with a margin for orbital
          curvature), then Newton iteration on the range rate finds the exact time of closest approach (TCA). A brute-force
          test confirms that nothing is missed and nothing is spurious.
        </p>

        <h2>3 · Collision probability</h2>
        <p>
          At TCA the relative motion is effectively a straight line. Projecting both objects&apos; position uncertainty onto the
          plane perpendicular to the relative velocity gives a 2-D Gaussian. Pc is the share of it that falls inside the
          combined hard-body radius. Public element sets carry no covariance, so uncertainty comes from a documented model:
          errors in the radial, along-track and cross-track directions that grow with the data&apos;s age. The model can be
          re-fitted from the system&apos;s own element-set history (<code>orbitml calibrate</code>). Each event also gets a
          worst-case Pc and a <strong>dilution</strong> flag, raised when the uncertainty is so large that a low Pc
          isn&apos;t reassuring.
        </p>

        <h2>4 · Learning from real conjunction data</h2>
        <p>
          ESA&apos;s Collision Avoidance Challenge dataset holds 13,000 real events, each a series of conjunction data messages.
          The task is to forecast the final risk from messages issued at least two days earlier. The finding is that the latest
          message is an extremely strong forecast, and the official test set contains nine times more high-risk events than
          the training set. A label-shift correction that estimates the new prior with EM from unlabelled inputs is needed for
          a learned model to match the baseline. The <a href="/model" style={{ textDecoration: 'underline' }}>model card</a>{' '}
          shows every model with confidence intervals.
        </p>

        <h2>Limits</h2>
        <ul>
          <li>Public element sets are accurate to about a kilometre. Operators screen with precise ephemerides and real covariances.</li>
          <li>The catalog covers active satellites and major debris clouds, not every tracked fragment.</li>
          <li>Manoeuvres between element-set updates are not modelled.</li>
        </ul>
      </div>
    </div>
  );
}
