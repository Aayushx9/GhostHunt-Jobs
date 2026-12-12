const reviewButton = document.querySelector("#review-button");
const sampleSelect = document.querySelector("#sample-select");
if (reviewButton) {
  reviewButton.addEventListener("click", async () => {
    const button = reviewButton;
    button.disabled = true;
    button.textContent = "Loading saved Python review…";
    try {
      const response = await fetch("./data/sample-review.json");
      if (!response.ok) throw new Error("Saved sample output is unavailable");
      const samples = await response.json();
      const sample = samples[Number(sampleSelect.value)];
      document.querySelector("#sample-score").textContent = `${sample.review_score} / 100 · rule preview`;
      document.querySelector("#sample-title").textContent = sample.title;
      const list = document.querySelector("#evidence-list");
      list.replaceChildren();
      if (!sample.evidence.length) {
        const item = document.createElement("li");
        item.textContent = "No configured rule cues matched this illustrative posting.";
        list.append(item);
      } else {
        for (const [cue, value] of sample.evidence) {
          const item = document.createElement("li");
          item.textContent = `${cue} · ${value}`;
          list.append(item);
        }
      }
      document.querySelector("#sample-disclaimer").textContent = sample.disclaimer;
    } catch (error) {
      document.querySelector("#evidence-list").textContent = error.message;
    } finally {
      button.disabled = false;
      button.textContent = "Load Python sample analysis";
    }
  });
}
