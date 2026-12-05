import React from "react";
import Welcome from "./Welcome";
import TrainingPage from "./TrainingPage";
import InteractionPage from "./InteractionPage";
import PrepareDataPage from "./PrepareDataPage";
import TaskPanel from "./TaskPanel";
import { connect } from "react-redux";

function App({ activeComponent }) {
  let page;
  switch (activeComponent) {
    case "Welcome":
      page = <Welcome />;
      break;
    case "PrepareDataPage":
      page = <PrepareDataPage />;
      break;
    case "TrainingPage":
      page = <TrainingPage />;
      break;
    case "InteractionPage":
      page = <InteractionPage />;
      break;
    default:
      page = <Welcome />;
  }
  return (
    <React.Fragment>
      {page}
      <TaskPanel />
    </React.Fragment>
  );
}

const mapStateToProps = ({ activeComponent }) => ({
  activeComponent
});

export default connect(mapStateToProps)(App);
