import { createStore } from "redux";
import rootReducer from "./reducers";
import React from "react";
import { render } from "react-dom";
import { Provider } from "react-redux";
import App from "./components/App";

/**
 * Mount React immediately. Previously the UI waited for Emscripten
 * `run.js` / `run.wasm` (`onRuntimeInitialized`), so a WASM load failure
 * left a permanent blank page even though CRA had compiled successfully.
 * Training / Inference only need WebSocket; WASM is for geometry helpers.
 */
let appMounted = false;

function mountApp() {
  if (appMounted) return;
  appMounted = true;

  const store = createStore(
    rootReducer
    // window.__REDUX_DEVTOOLS_EXTENSION__ && window.__REDUX_DEVTOOLS_EXTENSION__()
  );

  render(
    <Provider store={store}>
      <App />
    </Provider>,
    document.getElementById("root")
  );
}

window.Module = {
  onRuntimeInitialized: function () {
    if (typeof console !== "undefined") {
      console.log("[wasm] run.js / run.wasm initialized");
    }
  },
};

mountApp();

const script = document.createElement("script");
script.src = "run.js";
script.async = true;
script.onerror = function () {
  console.warn(
    "[wasm] failed to load run.js — PreferenceSpace C++ helpers may be unavailable"
  );
};
document.body.appendChild(script);
