export function ProductHeader() {
  return (
    <header className="product-header">
      <div>
        <p className="eyebrow">AI Posture Assistant</p>
        <h1>Posture Coach for live exercise correction.</h1>
        <p className="hero-copy">
          Use live camera feedback during practice or upload a photo for a saved posture check.
          The system detects joints, scores form, and explains how to correct mistakes.
        </p>
      </div>
      <div className="product-metrics" aria-label="Product capabilities">
        <span>Live posture alerts</span>
        <span>Upload analysis</span>
        <span>Correction tips</span>
      </div>
    </header>
  );
}
