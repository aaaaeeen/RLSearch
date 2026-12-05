import React from "react";
import { connect } from "react-redux";
import { setActiveComponent } from "../actions";
import "../css/HomePage.css";

/* ---------- Icons ---------- */

const IconDatabase = () => (
  <svg className="workflow-card__header-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">
    <ellipse cx="12" cy="5" rx="8" ry="3" stroke="#2f3337" strokeWidth="1.8" />
    <path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5" stroke="#2f3337" strokeWidth="1.8" />
    <path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6" stroke="#2f3337" strokeWidth="1.8" />
  </svg>
);

const IconChart = () => (
  <svg className="workflow-card__header-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">
    <path d="M4 19V5" stroke="#2f3337" strokeWidth="1.8" strokeLinecap="round" />
    <path d="M4 19h16" stroke="#2f3337" strokeWidth="1.8" strokeLinecap="round" />
    <rect x="7" y="11" width="3" height="6" rx="0.8" fill="#2f3337" />
    <rect x="12" y="8" width="3" height="9" rx="0.8" fill="#2f3337" />
    <rect x="17" y="5" width="3" height="12" rx="0.8" fill="#2f3337" />
  </svg>
);

const IconSearch = () => (
  <svg className="workflow-card__header-icon" viewBox="0 0 24 24" fill="none" aria-hidden="true">
    <circle cx="11" cy="11" r="6.5" stroke="#2f3337" strokeWidth="1.8" />
    <path d="M16 16l4.5 4.5" stroke="#2f3337" strokeWidth="1.8" strokeLinecap="round" />
  </svg>
);

/* ---------- Illustrations ---------- */

const DataCleaningIllustration = () => (
  <div className="workflow-illus" aria-hidden="true">
    <svg viewBox="0 0 280 90" width="100%" height="63">
      {/* Raw cluster */}
      <circle cx="28" cy="28" r="5" fill="#9ec9ef" opacity="0.7" />
      <circle cx="48" cy="22" r="7" fill="#6aadde" opacity="0.55" />
      <circle cx="42" cy="42" r="4" fill="#b8d8f2" />
      <circle cx="62" cy="36" r="6" fill="#4a9ad4" opacity="0.65" />
      <circle cx="34" cy="58" r="5.5" fill="#c5dff5" />
      <circle cx="58" cy="58" r="4" fill="#7ab8e6" opacity="0.8" />
      <circle cx="74" cy="48" r="3.5" fill="#a8cff0" />
      <circle cx="22" cy="44" r="3" fill="#8ec0ea" opacity="0.6" />
      <circle cx="70" cy="24" r="3" fill="#d0e6f8" />
      <text x="48" y="82" textAnchor="middle" fill="#667085" fontSize="11" fontFamily="sans-serif">
        Raw Data
      </text>

      {/* Arrow */}
      <path d="M98 42h52" stroke="#1890ff" strokeWidth="2.2" strokeLinecap="round" />
      <path d="M142 35l12 7-12 7" fill="none" stroke="#1890ff" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />

      {/* Cleaned cluster */}
      <circle cx="192" cy="32" r="5" fill="#1890ff" />
      <circle cx="214" cy="32" r="5" fill="#1890ff" />
      <circle cx="236" cy="32" r="5" fill="#1890ff" />
      <circle cx="203" cy="52" r="5" fill="#3aa7ff" />
      <circle cx="225" cy="52" r="5" fill="#3aa7ff" />
      <text x="214" y="82" textAnchor="middle" fill="#667085" fontSize="11" fontFamily="sans-serif">
        Cleaned Data
      </text>
    </svg>
  </div>
);

const EntityMatchingIllustration = () => (
  <div className="workflow-illus workflow-illus--tall" aria-hidden="true">
    <svg viewBox="0 0 280 130" width="100%" height="84">
      {/* Left items */}
      <rect x="8" y="10" width="70" height="22" rx="6" fill="#fff" stroke="#d0e4f7" />
      <rect x="8" y="40" width="70" height="22" rx="6" fill="#fff" stroke="#d0e4f7" />
      <rect x="8" y="70" width="70" height="22" rx="6" fill="#fff" stroke="#d0e4f7" />
      <text x="43" y="25" textAnchor="middle" fill="#2f3337" fontSize="11" fontFamily="sans-serif" fontWeight="600">item1</text>
      <text x="43" y="55" textAnchor="middle" fill="#2f3337" fontSize="11" fontFamily="sans-serif" fontWeight="600">item2</text>
      <text x="43" y="85" textAnchor="middle" fill="#2f3337" fontSize="11" fontFamily="sans-serif" fontWeight="600">item3</text>
      <text x="43" y="108" textAnchor="middle" fill="#98a2b3" fontSize="12" fontFamily="sans-serif">…</text>

      {/* Right sources */}
      <rect x="186" y="10" width="86" height="22" rx="6" fill="#fff" stroke="#d0e4f7" />
      <rect x="186" y="40" width="86" height="22" rx="6" fill="#fff" stroke="#d0e4f7" />
      <rect x="186" y="70" width="86" height="22" rx="6" fill="#fff" stroke="#d0e4f7" />
      <text x="229" y="25" textAnchor="middle" fill="#2f3337" fontSize="10.5" fontFamily="sans-serif">Command</text>
      <text x="229" y="55" textAnchor="middle" fill="#2f3337" fontSize="10.5" fontFamily="sans-serif">Discussion</text>
      <text x="229" y="85" textAnchor="middle" fill="#2f3337" fontSize="10.5" fontFamily="sans-serif">Description</text>
      <text x="229" y="108" textAnchor="middle" fill="#98a2b3" fontSize="12" fontFamily="sans-serif">…</text>

      {/* Matching curves */}
      <path d="M78 21 C120 21, 140 21, 186 21" fill="none" stroke="#1890ff" strokeWidth="1.8" />
      <path d="M78 51 C120 51, 140 81, 186 81" fill="none" stroke="#52c41a" strokeWidth="1.8" />
      <path d="M78 81 C120 81, 140 51, 186 51" fill="none" stroke="#fa8c16" strokeWidth="1.8" />

      {/* Enhanced pool label */}
      <rect x="70" y="114" width="140" height="14" rx="4" fill="#eef7ff" stroke="#b7d7f5" />
      <text x="140" y="124" textAnchor="middle" fill="#1687e8" fontSize="9.5" fontFamily="sans-serif" fontWeight="600">
        Enhanced Entity Pool
      </text>
    </svg>
  </div>
);

const TrainingTrendChart = () => (
  <div className="workflow-illus" aria-hidden="true">
    <svg viewBox="0 0 280 92" width="100%" height="67">
      <text x="8" y="14" fill="#667085" fontSize="10" fontFamily="sans-serif">training time</text>
      <line x1="36" y1="18" x2="36" y2="84" stroke="#d9e6f2" strokeWidth="1" />
      <line x1="36" y1="84" x2="262" y2="84" stroke="#d9e6f2" strokeWidth="1" />
      <path
        d="M36 76 L70 68 L100 72 L130 54 L160 58 L190 40 L220 34 L250 24"
        fill="none"
        stroke="#1890ff"
        strokeWidth="2.4"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <path
        d="M36 76 L70 68 L100 72 L130 54 L160 58 L190 40 L220 34 L250 24 L250 84 L36 84 Z"
        fill="url(#perfFill)"
        opacity="0.35"
      />
      <defs>
        <linearGradient id="perfFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#1890ff" stopOpacity="0.45" />
          <stop offset="100%" stopColor="#1890ff" stopOpacity="0.02" />
        </linearGradient>
      </defs>
    </svg>
  </div>
);

const QueryEfficiencyChart = () => (
  <div className="workflow-illus" aria-hidden="true">
    <svg viewBox="0 0 280 92" width="100%" height="67">
      <text x="8" y="14" fill="#667085" fontSize="10" fontFamily="sans-serif">number of questions</text>
      <line x1="36" y1="18" x2="36" y2="84" stroke="#d9e6f2" strokeWidth="1" />
      <line x1="36" y1="84" x2="262" y2="84" stroke="#d9e6f2" strokeWidth="1" />
      <path
        d="M36 28 L70 36 L100 34 L130 48 L160 54 L190 64 L220 68 L250 72"
        fill="none"
        stroke="#1890ff"
        strokeWidth="2.4"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <path
        d="M36 28 L70 36 L100 34 L130 48 L160 54 L190 64 L220 68 L250 72 L250 84 L36 84 Z"
        fill="url(#qFill)"
        opacity="0.35"
      />
      <defs>
        <linearGradient id="qFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#1890ff" stopOpacity="0.4" />
          <stop offset="100%" stopColor="#1890ff" stopOpacity="0.02" />
        </linearGradient>
      </defs>
    </svg>
  </div>
);

const InteractiveSearchIllustration = () => (
  <div className="workflow-illus workflow-illus--choose" aria-hidden="true">
    <div className="choose-list">
      <div className="choose-list__row">
        <span className="choose-list__id">item1</span>
        <span className="choose-list__text">A pharmaceutical compound…</span>
        <span className="choose-list__btn">Choose</span>
      </div>
      <div className="choose-list__row">
        <span className="choose-list__id">item2</span>
        <span className="choose-list__text">A protein related to disease…</span>
        <span className="choose-list__btn">Choose</span>
      </div>
    </div>
  </div>
);

const TreeTraversalIllustration = () => (
  <div className="workflow-illus workflow-illus--tall" aria-hidden="true">
    <svg viewBox="0 0 280 130" width="100%" height="84">
      {/* Edges — muted */}
      <path d="M140 22 L70 52" stroke="#c5d9ec" strokeWidth="1.6" />
      <path d="M140 22 L140 52" stroke="#faad14" strokeWidth="2.2" />
      <path d="M140 22 L210 52" stroke="#c5d9ec" strokeWidth="1.6" />
      <path d="M70 62 L40 92" stroke="#c5d9ec" strokeWidth="1.4" />
      <path d="M70 62 L90 92" stroke="#c5d9ec" strokeWidth="1.4" />
      <path d="M140 62 L120 92" stroke="#c5d9ec" strokeWidth="1.4" />
      <path d="M140 62 L160 92" stroke="#faad14" strokeWidth="2.2" />
      <path d="M210 62 L190 92" stroke="#c5d9ec" strokeWidth="1.4" />
      <path d="M210 62 L240 92" stroke="#c5d9ec" strokeWidth="1.4" />

      {/* Root — highlighted path */}
      <rect x="118" y="8" width="44" height="22" rx="6" fill="#ffd666" stroke="#faad14" />
      {/* Level 1 */}
      <rect x="48" y="42" width="44" height="22" rx="6" fill="#e8f4fc" stroke="#b7d7f5" />
      <rect x="118" y="42" width="44" height="22" rx="6" fill="#ffd666" stroke="#faad14" />
      <rect x="188" y="42" width="44" height="22" rx="6" fill="#e8f4fc" stroke="#b7d7f5" />
      {/* Leaves */}
      <rect x="22" y="88" width="36" height="20" rx="5" fill="#eef5fb" stroke="#d0e4f7" />
      <rect x="72" y="88" width="36" height="20" rx="5" fill="#eef5fb" stroke="#d0e4f7" />
      <rect x="102" y="88" width="36" height="20" rx="5" fill="#eef5fb" stroke="#d0e4f7" />
      <rect x="142" y="88" width="36" height="20" rx="5" fill="#ffd666" stroke="#faad14" />
      <rect x="172" y="88" width="36" height="20" rx="5" fill="#eef5fb" stroke="#d0e4f7" />
      <rect x="222" y="88" width="36" height="20" rx="5" fill="#eef5fb" stroke="#d0e4f7" />
    </svg>
  </div>
);

const ReturnResultBanner = () => (
  <div className="return-result-banner">
    <span className="return-result-banner__icon" aria-hidden="true">✓</span>
    <div>
      <p className="return-result-banner__title">Return preferred item</p>
      <p className="return-result-banner__desc">
        Return the most relevant item based on the final interaction path.
      </p>
    </div>
  </div>
);

/* ---------- Building blocks ---------- */

const WorkflowStep = ({ index, title, description, children }) => (
  <div className="workflow-step">
    <div className="workflow-step__head">
      <span className="workflow-step__badge">{index}</span>
      <div>
        <h3 className="workflow-step__title">{title}</h3>
        <p className="workflow-step__desc">{description}</p>
      </div>
    </div>
    {children}
  </div>
);

const WorkflowCard = ({ title, subtitle, icon, children, onClick, ctaLabel, className }) => {
  const onKeyDown = (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onClick();
    }
  };

  return (
    <div
      className={`workflow-card${className ? ` ${className}` : ""}`}
      role="button"
      tabIndex={0}
      onClick={onClick}
      onKeyDown={onKeyDown}
      aria-label={`Open ${title} module`}
    >
      <div className="workflow-card__header">
        {icon}
        <h2 className="workflow-card__header-title">{title}</h2>
      </div>
      <div className="workflow-card__body">
        {subtitle ? <p className="workflow-card__module-sub">{subtitle}</p> : null}
        {children}
      </div>
      <div className="workflow-card__footer">
        <button
          type="button"
          className="workflow-card__cta"
          onClick={(e) => {
            e.stopPropagation();
            onClick();
          }}
        >
          {ctaLabel || "Open Module"}
        </button>
      </div>
    </div>
  );
};

/* ---------- Page ---------- */

class Welcome extends React.Component {
  handleNavigate = (path) => {
    if (path === "/prepare") {
      this.props.startPrepare();
    } else if (path === "/training") {
      this.props.startTraining();
    } else if (path === "/interaction") {
      this.props.startInteraction();
    }
  };

  render() {
    return (
      <div className="home-overview">
        <div className="home-overview__panel">
          <h1 className="home-overview__title">
            Interactive Search With Reinforcement Learning
          </h1>
          <p className="home-overview__subtitle">
            Prepare enhanced entity data → train the search policy → interactive inference
          </p>

          <div className="home-overview__grid">
            <WorkflowCard
              title="Prepare Data"
              subtitle="Clean raw data and construct an enhanced entity pool."
              icon={<IconDatabase />}
              onClick={() => this.handleNavigate("/prepare")}
              ctaLabel="Open Prepare Data"
            >
              <WorkflowStep
                index={1}
                title="Data Cleaning"
                description="Remove noisy or incomplete records and keep reliable structured entities."
              >
                <DataCleaningIllustration />
              </WorkflowStep>
              <WorkflowStep
                index={2}
                title="Entity Matching"
                description="Align structured entities with textual evidence to build an enhanced entity pool."
              >
                <EntityMatchingIllustration />
              </WorkflowStep>
            </WorkflowCard>

            <WorkflowCard
              title="Training"
              subtitle="Learn an efficient interactive search policy."
              icon={<IconChart />}
              className="workflow-card--training"
              onClick={() => this.handleNavigate("/training")}
              ctaLabel="Open Training"
            >
              <WorkflowStep
                index={1}
                title="Search Policy Training"
                description="Optimize the search policy through reinforcement learning."
              >
                <TrainingTrendChart />
              </WorkflowStep>
              <WorkflowStep
                index={2}
                title="Query Efficiency"
                description="Learn to find target items with fewer questions."
              >
                <QueryEfficiencyChart />
              </WorkflowStep>
            </WorkflowCard>

            <WorkflowCard
              title="Inference"
              subtitle="Interactively narrow down preferences and return results."
              icon={<IconSearch />}
              onClick={() => this.handleNavigate("/interaction")}
              ctaLabel="Open Inference"
            >
              <WorkflowStep
                index={1}
                title="Interactive Search"
                description="Present comparison options and receive user choices."
              >
                <InteractiveSearchIllustration />
              </WorkflowStep>
              <WorkflowStep
                index={2}
                title="Search Tree Traversal"
                description="Traverse the search tree according to user feedback."
              >
                <TreeTraversalIllustration />
              </WorkflowStep>
              <ReturnResultBanner />
            </WorkflowCard>
          </div>
        </div>
      </div>
    );
  }
}

const mapDispatchToProps = (dispatch) => ({
  startPrepare: () => dispatch(setActiveComponent("PrepareDataPage")),
  startTraining: () => dispatch(setActiveComponent("TrainingPage")),
  startInteraction: () => dispatch(setActiveComponent("InteractionPage")),
});

export default connect(null, mapDispatchToProps)(Welcome);
