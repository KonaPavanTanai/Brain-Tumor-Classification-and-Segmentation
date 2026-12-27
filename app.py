"""Run: streamlit run app.py"""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, BadZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from brain_mri import CLASSES, DISPLAY
from brain_mri.imaging import read_upload, normalize, to_gif, mask_png, overlay
from brain_mri.inference import load_models, load_metrics, analyze
from brain_mri.gradcam import build_gradcam_model, explain

ROOT=Path(__file__).resolve().parent
ARTIFACTS=ROOT/"artifacts"
st.set_page_config(page_title="Brain Tumor Analysis System",page_icon="🧠",layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1300px; padding-top: 2.4rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {padding: 1rem; border: 1px solid #26364a; border-radius: 12px; background:#111b2b;}
[data-testid="stMetricValue"] {font-size: 1.75rem; color: #d7f6f4;}
[data-testid="stImage"] img {border-radius: 8px;}
[data-testid="stFileUploaderDropzone"] {background: #152337; border: 1px dashed #456177; border-radius: 12px;}
h1,h2,h3 {letter-spacing: -0.025em;}
</style>
""",unsafe_allow_html=True)

def signatures():
    names=("classification_model.keras","segmentation_model.keras","classification_metrics.json","segmentation_metrics.json")
    files=[ARTIFACTS/n for n in names]
    if not files[0].exists() or not files[2].exists(): return ()
    if files[1].exists()!=files[3].exists(): return ()
    return tuple((f.name,f.stat().st_mtime_ns,f.stat().st_size) for f in files if f.exists())

@st.cache_resource
def cached_models(sig):
    return load_models(ARTIFACTS,allow_classification_only=True)

@st.cache_resource
def cached_gradcam(sig):
    return build_gradcam_model(cached_models(sig)[0])

def metric_or_dash(m,key,digits=3):
    return f"{m[key]:.{digits}f}" if key in m else "—"

def benchmark():
    st.subheader("Model performance")
    st.caption("Evaluation metrics for saved models, not from the currently uploaded MRI. The official test sets were inspected in prior development iterations; these are development benchmarks, not independent clinical validation.")
    cm=load_metrics(ARTIFACTS,"classification"); sm=load_metrics(ARTIFACTS,"segmentation")
    a,b,c,d=st.columns(4)
    a.metric("Classification accuracy",f"{cm['accuracy']:.2%}" if "accuracy" in cm else "Not evaluated")
    b.metric("Macro F1",metric_or_dash(cm.get("report",{}).get("macro avg",{}),"f1-score"))
    c.metric("Segmentation Dice",metric_or_dash(sm,"dice"))
    d.metric("Segmentation IoU",metric_or_dash(sm,"iou"))
    with st.expander("Reference benchmark · seniors’ report (not this model)"):
        st.write("CNN accuracy: 97.12% · Hybrid classification accuracy: 97.00% · Dice: 0.88")
        st.caption("Reported in the supplied project report (Figure 8.9). A valid improvement claim requires equivalent datasets and evaluation protocols.")
    if cm:
        st.markdown("#### Classification evaluation")
        st.caption(cm.get("model","Classification model"))
        st.caption(f"Test slices: {cm['n_test']} · Patient identifiers present throughout: {cm['patient_ids_available']}")
        if not cm["patient_ids_available"]: st.warning("Patient-independent classification evaluation cannot be established from this dataset.")
        st.dataframe(pd.DataFrame(cm["confusion_matrix"],index=[DISPLAY[x] for x in CLASSES],columns=[DISPLAY[x] for x in CLASSES]),width="stretch")
        st.caption("Confusion matrix: rows = true class; columns = predicted class.")
        st.dataframe(pd.DataFrame(cm["report"]).T,width="stretch")
        hist=cm.get("history",{})
        if "initial" in hist: plot_history(hist["initial"],"accuracy","Initial training")
        if "fine_tune" in hist: plot_history(hist["fine_tune"],"accuracy","Fine-tuning")
        if "validation_accuracy" in cm:
            st.metric("Selected validation accuracy",f"{cm['validation_accuracy']:.2%}")
        if cm.get("selection_trials"):
            with st.expander("Validation model-selection trials"):
                st.dataframe(pd.DataFrame(cm["selection_trials"]),width="stretch")
    if sm:
        st.markdown("#### Segmentation evaluation")
        st.caption(sm.get("model","Segmentation model"))
        st.caption(f"Test slices: {sm['n_test']} · Test patients: {sm['patients_test']} · Patient-macro Dice: {sm['patient_macro_dice']:.3f}")
        st.write("Mean Dice by tumor category")
        st.bar_chart(pd.Series(sm["dice_by_class"],name="Dice"))
        if sm.get("history"): plot_history(sm["history"],"hard_dice","Original weight-training and validation Dice (threshold 0.5)")
        if sm.get("postprocess") is not None:
            st.caption(f"Validation-selected refinement: {sm.get('tta_mode')} · threshold {sm.get('threshold')} · {sm.get('postprocess')}")
    if not cm and not sm: st.info("Train the models to generate results here. No synthetic accuracy or training curves are shown.")
    baseline=ROOT/"baseline_artifacts"
    pairs=[]
    for task,current,keys in [("classification",cm,["accuracy","balanced_accuracy","log_loss"]),("segmentation",sm,["dice","iou","patient_macro_dice"])]:
        previous=load_metrics(baseline,task)
        if current and previous and current.get("manifest_sha256") and current["manifest_sha256"]==previous.get("manifest_sha256"):
            for key in keys:
                pairs.append({"Task":task,"Metric":key,"Baseline":previous[key],"Improved":current[key],"Change":current[key]-previous[key]})
    if pairs:
        st.markdown("#### Matched-manifest baseline comparison")
        st.dataframe(pd.DataFrame(pairs),width="stretch")
    st.caption("The two tasks are evaluated separately; their datasets may overlap. These metrics are not an end-to-end clinical validation.")

def plot_history(hist,key,title):
    st.write(title)
    if key in hist and "val_"+key in hist:
        st.line_chart(pd.DataFrame({"Training":hist[key],"Validation":hist["val_"+key]},index=np.arange(1,len(hist[key])+1)))
    if "loss" in hist and "val_loss" in hist:
        st.caption("Training / validation loss")
        st.line_chart(pd.DataFrame({"Training":hist["loss"],"Validation":hist["val_loss"]},index=np.arange(1,len(hist["loss"])+1)))

def export_results(results):
    rows=[]
    for r in results:
        rows.append({"slice":r["name"],"predicted_class":r["prediction"],"confidence":r["confidence"],
                     "mask_status":r.get("mask_status","skipped" if r["mask"] is None else "generated"),"mask_area_pixels":r["area"],
                     **{f"p_{k}":float(v) for k,v in zip(CLASSES,r["probabilities"])}})
    return pd.DataFrame(rows)

def archive_masks(results):
    out=io.BytesIO()
    with ZipFile(out,"w",ZIP_DEFLATED) as z:
        for i,r in enumerate(results):
            if r["mask"] is not None: z.writestr(f"mask_{i+1:04d}.png",mask_png(r["mask"]))
        z.writestr("slice_results.csv",export_results(results).to_csv(index=False))
        z.writestr("README.txt","Research prototype. Masks are binary pixel arrays in input image coordinates. Not for diagnosis.")
    return out.getvalue()

def gradcam_view(image, r, selected, sig):
    st.subheader("Grad-CAM explainability")
    st.caption(f"Class explained: {DISPLAY[r['prediction']]} · MRI slice {selected}")
    # Only calculate the currently selected slice. Cache its map in session memory
    # across reruns, avoiding gradient computation again for the download buttons.
    cache_key=(st.session_state.get("analysis_key"),sig,selected,r["prediction"])
    if st.session_state.get("gradcam_key")!=cache_key:
        st.session_state.pop("gradcam_result",None)
        try:
            with st.spinner("Generating classifier Grad-CAM…"):
                cm=load_metrics(ARTIFACTS,"classification")
                heat=explain(cached_gradcam(sig),image,CLASSES.index(r["prediction"]),cm.get("tta_hflip",False))
                st.session_state["gradcam_result"]=heat
                st.session_state["gradcam_key"]=cache_key
        except Exception as e:
            st.error(f"Grad-CAM could not be generated: {e}")
            return
    heat=st.session_state["gradcam_result"]
    one,two,three=st.columns(3)
    one.image(r["original"],caption="Original MRI",width="stretch")
    two.image(heat.heatmap_image,caption="Grad-CAM heatmap",width="stretch")
    three.image(heat.overlay,caption="Grad-CAM overlay",width="stretch")
    st.markdown(
        '<div style="display:flex;align-items:center;gap:12px;max-width:420px;margin:6px 0 6px">'
        '<span style="font-size:0.8rem">Lower</span>'
        '<div style="height:8px;border-radius:4px;flex:1;background:linear-gradient(90deg,#08133d,#174d9b,#0cadbe,#fcd940,#f76b24,#c41828)"></div>'
        '<span style="font-size:0.8rem">Higher</span></div>',unsafe_allow_html=True)
    if not heat.has_positive_evidence:
        st.info("No positive class evidence at this feature-map resolution.")
    st.caption("Relative positive contribution to the predicted class margin, combining both encoders. "
               "The coarse attention map is not a tumor segmentation or a probability.")
    a,b=st.columns(2)
    for col,pic,name,label in [(a,heat.heatmap_image,"heatmap","Download heatmap"),(b,heat.overlay,"overlay","Download overlay")]:
        buf=io.BytesIO(); pic.save(buf,format="PNG")
        col.download_button(label,buf.getvalue(),f"gradcam_{name}_slice_{selected}.png","image/png",
                            key=f"gradcam_{name}_{selected}",width="stretch")

def result_view(results,probs,elapsed,slices,sig):
    st.divider()
    st.subheader("Classification result")
    idx=int(probs.argmax()); confidence=float(probs[idx])
    a,b,c,d=st.columns(4)
    a.metric("Slice-average class",DISPLAY[CLASSES[idx]])
    b.metric("Mean model score",f"{confidence:.1%}")
    c.metric("Masks generated",f"{sum(r['mask'] is not None for r in results)} / {len(results)}")
    d.metric("Analysis time",f"{elapsed:.1f}s")
    if confidence<.65: st.warning("Low aggregate confidence. Review the individual slices; no reliable classification is established.")
    st.caption("Aggregate = mean predicted probabilities across slices. This is not a calibrated patient-level diagnosis.")
    st.bar_chart(pd.Series({DISPLAY[k]:float(v) for k,v in zip(CLASSES,probs)},name="Mean probability"))
    st.subheader("Tumor segmentation")
    selected=st.slider("MRI slice",1,len(results),1) if len(results)>1 else 1
    r=results[selected-1]
    st.caption(f"{r['name']} · {DISPLAY[r['prediction']]} · model score {r['confidence']:.1%}")
    cols=st.columns(3)
    cols[0].image(r["original"],caption="Original MRI",width="stretch")
    if r["mask"] is None:
        cols[1].info("Segmentation model not trained yet." if r.get("mask_status")=="segmenter_unavailable" else "Segmentation skipped by classifier gate.")
        cols[2].image(r["original"],caption="No overlay generated",width="stretch")
    else:
        cols[1].image(Image.fromarray(r["mask"].astype(np.uint8)*255),caption="Binary predicted mask",width="stretch")
        cols[2].image(r["overlay"],caption=f"Overlay · {r['area']:,} mask pixels",width="stretch")
        if r["area"]==0: st.info("The segmenter produced an empty mask at its selected threshold. This is not proof of absence.")
    st.caption("Mask area is a pixel count, not physical size or volume.")
    gradcam_view(slices[selected-1].image,r,selected,sig)
    with st.expander("Slice gallery"):
        # Render a page of images at a time, in natural filename order.
        page_count=(len(results)+7)//8
        page=st.number_input("Gallery page",1,page_count,1)
        shown=results[(page-1)*8:page*8]
        gallery=st.columns(2)
        for i,rr in enumerate(shown):
            with gallery[i%2]:
                l,rcol=st.columns(2)
                l.image(rr["original"],caption="Original",width="stretch")
                rcol.image(rr["overlay"],caption=f"Mask pixels: {rr['area']}" if rr["area"] is not None else "Skipped",width="stretch")
    st.subheader("Slice animation and exports")
    gif=to_gif([r["overlay"] for r in results])
    preview,downloads=st.columns([1,2])
    preview.image(gif,caption="Ordered slices (overlay when mask exists)")
    downloads.download_button("Download GIF",gif,"mri_overlays.gif","image/gif",width="stretch")
    downloads.download_button("Download slice results CSV",export_results(results).to_csv(index=False),"slice_results.csv","text/csv",width="stretch")
    downloads.download_button("Download binary masks ZIP",archive_masks(results),"predicted_masks.zip","application/zip",width="stretch")
    st.dataframe(export_results(results),width="stretch")

def demo():
    st.subheader("Visualization example")
    st.warning("Synthetic geometric phantom only — not an MRI, not a model prediction, no accuracy or confidence.")
    y,x=np.mgrid[-1:1:256j,-1:1:256j]
    brain=(x*x/.72**2+y*y/.88**2)<1
    phantom=np.where(brain,95+40*np.sin(8*x)**2+20*np.cos(10*y)**2,0.)
    lesion=((x+.23)**2/.18**2+(y-.1)**2/.25**2)<1
    phantom[lesion]=210
    im=Image.fromarray(phantom.astype(np.uint8))
    a,b,c=st.columns(3)
    a.image(im,caption="Synthetic input",width="stretch")
    b.image(Image.fromarray(lesion.astype(np.uint8)*255),caption="Known synthetic mask",width="stretch")
    c.image(overlay(im,lesion),caption="Overlay example",width="stretch")
    st.download_button("Download example GIF",to_gif([im,overlay(im,lesion)]),"synthetic_example.gif","image/gif")

st.title("🧠 Brain Tumor Analysis System")
st.caption("MRI slice classification, tumor-region segmentation and Grad-CAM explainability")
sig=signatures()
analysis_tab,performance_tab=st.tabs(["MRI analysis","Performance"])
with analysis_tab:
    st.markdown("#### Upload MRI images")
    uploaded=st.file_uploader("Upload a ZIP of slices from one scan, or one image",type=["zip","png","jpg","jpeg","bmp","tif","tiff"],help="Up to 500 images and 200 MB; 2D raster image exports only.")
    if uploaded:
        blob=uploaded.getvalue(); key=hashlib.sha256(blob).hexdigest()
        if st.session_state.get("analysis_key")!=key:
            st.session_state.pop("analysis_result",None); st.session_state.pop("gradcam_result",None); st.session_state.pop("gradcam_key",None); st.session_state["analysis_key"]=key
        try:
            if "decoded_upload" not in st.session_state or st.session_state["decoded_upload"][0]!=key:
                st.session_state["decoded_upload"]=(key,read_upload(blob,uploaded.name))
            slices,skipped=st.session_state["decoded_upload"][1]
            st.success(f"File loaded successfully · {len(slices)} readable slice(s)")
            if skipped: st.warning(f"Skipped {len(skipped)} unreadable image(s).")
            st.markdown("#### Input preview")
            cols=st.columns(4)
            for i,s in enumerate(slices[:4]): cols[i].image(normalize(s.image),caption=s.name.split("/")[-1],width="stretch")
            with st.expander("Analysis settings"):
                segment_all=st.checkbox("Segment every slice (disable classifier gate)",value=False)
                gate=st.slider("No-tumor score required to skip segmentation",.6,.99,.8,.01)
                st.caption("This gate trades computational cost against the risk of missing a tumor mask. It is user-adjustable, not clinically validated.")
            if not sig: st.info("Upload preview works now. Run the training pipeline to enable actual classification and segmentation.")
            elif len(sig)==2: st.info("Real classification is available. Segmentation will be enabled after the segmenter finishes training.")
            if st.button("Run analysis",type="primary",disabled=not sig,width="content"):
                st.session_state.pop("analysis_result",None)
                st.session_state.pop("gradcam_result",None); st.session_state.pop("gradcam_key",None)
                bar=st.progress(0,text="Loading trained models")
                try:
                    models=cached_models(sig)
                    st.session_state["analysis_result"]=analyze(slices,models,segment_all,gate,progress=lambda v:bar.progress(v,text="Analyzing MRI slices"))
                    st.session_state["result_settings"]=(segment_all,gate,sig)
                except Exception as e:
                    st.error(f"Analysis could not complete: {e}")
                finally: bar.empty()
            if "analysis_result" in st.session_state:
                if st.session_state.get("result_settings")!=(segment_all,gate,sig):
                    st.warning("Settings/model files changed. Run analysis again to refresh the result.")
                else: result_view(*st.session_state["analysis_result"],slices,sig)
        except (ValueError,OSError,BadZipFile) as e:
            st.error(f"Unable to read upload: {e}")
    else:
        st.session_state.pop("analysis_result",None)
        st.session_state.pop("decoded_upload",None)
        st.session_state.pop("gradcam_result",None); st.session_state.pop("gradcam_key",None)
        st.info("Select a ZIP containing sequential MRI slices to begin.")
    with st.expander("See a synthetic visualization example"): demo()
with performance_tab: benchmark()
st.divider()
status_a,status_b=st.columns([3,1])
status_a.caption("Research prototype · Not clinically validated · Use de-identified images.")
if sig and len(sig)==4: status_b.success("Both models ready")
elif sig: status_b.info("Classifier ready; segmentation pending")
else: status_b.info("Training required")
