import React from "react";
import Slider from "react-slick";
import { FontAwesomeIcon } from "@fortawesome/react-fontawesome";
import { faAngleUp, faAngleDown } from "@fortawesome/free-solid-svg-icons";
import { connect } from "react-redux";


function Line({ color }) {
  return (
    <div
      style={{
        width: "100%",
        height: "2rem",
        alignItems: "center",
        display: "flex"
      }}
    >
      <div style={{ width: "100%", height: "2px", backgroundColor: color }} />
    </div>
  );
}

function SlideItem({ text }) {
  return (
    <div
      style={{
        height: "2rem",
        alignItems: "center",
        display: "flex",
        justifyContent: "center"
      }}
    >
      {text}
    </div>
  );
}

const FALLBACK_LABELS = ["Year", "Price", "Mileage", "Tax"];

// show/change the selected attributes for displaying the convex hull
class Legend extends React.Component {
  labelsFromProps(props) {
    const fromProp = props.attributeLabels;
    if (fromProp && fromProp.length) return fromProp;
    const fromStore = props.attributes;
    if (Array.isArray(fromStore) && fromStore.length && typeof fromStore[0] === "string") {
      return fromStore.map((a) => a.charAt(0).toUpperCase() + a.slice(1));
    }
    return FALLBACK_LABELS;
  }

  constructor(props) {
    super(props);
    this.attributes = this.labelsFromProps(props);
  }

  componentDidUpdate(prevProps) {
    const next = this.labelsFromProps(this.props);
    const prev = this.labelsFromProps(prevProps);
    if (next.join("|") !== prev.join("|")) {
      this.attributes = next;
      this.forceUpdate();
    }
  }

  render() {
    const labels = this.labelsFromProps(this.props);
    const settings = {
      dots: false,
      infinite: true,
      speed: 500,
      slidesToShow: 3,
      slidesToScroll: 1,
      vertical: true,
      verticalSwiping: true,
      arrows: false,
      swipeToSlide: true,
      afterChange: this.props.changeStartingIndex
    };
    return (
      <div
        title="Click the arrows to change the selected attributes for displaying the convex hull."
        style={{
          width: "12rem"
        }}
      >
          <br /><br /><br /><br />
        <div
          style={{
            alignItems: "center",
            width: "4rem",
            display: "inline-block",
            verticalAlign: "middle"
          }}
        >
          <Line color="#ff0000" />
          <Line color="#00ff00" />
          <Line color="#0000ff" />
        </div>
        <div
          style={{
            width: "8rem",
            display: "inline-block",
            verticalAlign: "middle"
          }}
        >
          <div
            onClick={() => this.slider.slickPrev()}
            style={{ cursor: "pointer" }}
          >
            <FontAwesomeIcon icon={faAngleUp} />
          </div>
            <Slider {...settings} ref={self => (this.slider = self)}>
                {labels.map((attr, key) => (<SlideItem key={`a-${key}-${attr}`} text={attr}/>))}
                {labels.map((attr, key) => (<SlideItem key={`b-${key}-${attr}`} text={attr}/>))}
            </Slider>
          <div
            onClick={() => this.slider.slickNext()}
            style={{ cursor: "pointer" }}
          >
            <FontAwesomeIcon icon={faAngleDown} />
          </div>
        </div>
      </div>
    );
  }
}

const mapStateToProps = ({ mask, attributes, selectedDataset }) => ({
    mask,
    attributes,
    selectedDataset
});

export default connect(mapStateToProps)(Legend);
