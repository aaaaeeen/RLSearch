const STORAGE_KEY = "rlsearch_last_training_dataset";

export function saveLastTrainingDataset(sel) {
    if (!sel || sel.use_legacy_car) return;
    try {
        const payload = {
            brand_id: sel.brand_id,
            sample_n: sel.sample_n,
            seed: sel.seed,
            extra_attrs: sel.extra_attrs || [],
            filter_attrs: sel.filter_attrs || [],
            filter_values: sel.filter_values || {},
            core_attrs: sel.core_attrs || sel.selected_core_attributes || [],
            attributes: sel.attributes || [],
            config_id: sel.config_id || undefined,
            pool_mode: sel.pool_mode,
            enhanced_pool_id: sel.enhanced_pool_id || undefined,
            dataset_id: sel.dataset_id || undefined,
            saved_at: Date.now(),
        };
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch (e) {
        /* ignore quota / private mode */
    }
}

export function loadLastTrainingDataset() {
    try {
        const raw = window.localStorage.getItem(STORAGE_KEY);
        if (!raw) return null;
        const data = JSON.parse(raw);
        if (!data || typeof data !== "object") return null;
        return data;
    } catch (e) {
        return null;
    }
}
