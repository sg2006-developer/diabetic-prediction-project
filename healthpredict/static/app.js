// Progressive enhancement: the form works without JS (full page POST). With JS we submit in the
// background and swap in the server-rendered result, so there is one rendering path.
(function () {
  const form = document.getElementById("predict-form");
  const result = document.getElementById("result");
  if (!form || !result) return;

  const example = { Pregnancies: 2, Glucose: 148, BloodPressure: 72, SkinThickness: 35,
                    Insulin: "", BMI: 33.6, DiabetesPedigreeFunction: 0.627, Age: 50 };
  document.getElementById("fill-example").addEventListener("click", () => {
    for (const [k, v] of Object.entries(example)) form.elements[k].value = v;
  });

  function showFieldErrors(fields) {
    form.querySelectorAll(".field").forEach((el) => {
      el.classList.remove("has-error");
      el.querySelector(".error")?.remove();
      el.querySelector("input").removeAttribute("aria-invalid");
    });
    for (const [name, msg] of Object.entries(fields || {})) {
      const input = form.elements[name];
      if (!input) continue;
      const wrap = input.closest(".field");
      wrap.classList.add("has-error");
      input.setAttribute("aria-invalid", "true");
      const small = document.createElement("small");
      small.className = "error";
      small.textContent = msg;
      wrap.appendChild(small);
    }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = form.querySelector("button[type=submit]");
    button.disabled = true;
    button.textContent = "Predicting…";
    try {
      const resp = await fetch(form.action, {
        method: "POST", body: new FormData(form), headers: { "X-Requested-With": "fetch" },
      });
      result.innerHTML = await resp.text();
      const holder = result.querySelector("#field-errors");
      showFieldErrors(holder ? JSON.parse(holder.dataset.errors || "{}") : {});
      if (window.matchMedia("(max-width: 860px)").matches) result.scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      result.innerHTML = '<div class="alert">Network error. Please try again.</div>';
    } finally {
      button.disabled = false;
      button.textContent = "Predict risk";
    }
  });

  form.addEventListener("reset", () => showFieldErrors({}));
})();
