window.BiodiversityView = {
  name: 'BiodiversityView',
  setup() {
    const { ref, onMounted, onUnmounted, inject, computed, watch } = Vue;

    const chartRegister = window.ChartService.chartCategories["Biodiversity"];
    const mapRegister = window.MapService.mapCategories["Biodiversity"];
    const loadScript = window.loadScriptWithTracking;
    const VIEW_NAME = "Biodiversity";

    const yearIndex = ref(0);
    const selectYear = ref(2020);
    const selectRegion = inject("globalSelectedRegion");
    const availableRegionLevels = ['region_state', 'region_NRM'];
    const selectRegionLevel = ref('region_state');

    // ── Item families (GBF3 NVIS, GBF4 SNES / ECNES, GBF8 species) ─────────────
    // One map JS and one chart JS per item (create_report_layers.get_map2json_items,
    // create_report_data.write_item_charts); the family's index lists the items. Picking an
    // item loads its two files; only the shown item is held. The index lands on `window`,
    // which Vue does not track: each load bumps a tick the computeds read.
    const indexTick = ref(0);
    const chartTick = ref(0);
    const isItems = computed(() => !!mapRegister[selectMetric.value]?.items);
    const itemIndex = computed(() => {
      indexTick.value;
      const entry = mapRegister[selectMetric.value]?.items;
      return entry ? (window[entry.indexName] ?? null) : null;
    });
    const itemMap = Vue.shallowRef(null);        // {tree: {category: tree}, layers: {category: {combo: {year: leaf}}}}
    const itemCharts = Vue.shallowRef(null);     // {chart: {region_level: {region: data}}}
    const itemFilter = ref('');
    let loadedItem = null;
    let latestItem = null;

    const availableYears = ref([]);
    const availableUnit = window.ReportLabels.units;

    const METRIC_LABELS = {
      'quality': 'Quality', 'GBF2': 'GBF2', 'GBF3_NVIS': 'GBF3 NVIS',
      'GBF4_SNES': 'GBF4 SNES', 'GBF4_ECNES': 'GBF4 ECNES',
      'GBF8_GROUP': 'GBF8 Group', 'GBF8_SPECIES': 'GBF8 Species',
    };
    const METRIC_TO_SETTING = {
      'quality': null, 'GBF2': 'GBF2_TARGET',
      'GBF3_NVIS': 'WRITE_GBF3_NVIS',
      'GBF4_SNES': 'WRITE_GBF4_SNES',
      'GBF4_ECNES': 'WRITE_GBF4_ECNES',
      'GBF8_GROUP': 'GBF8_TARGET',
      'GBF8_SPECIES': 'GBF8_TARGET',
    };

    const availableMetrics = ref(['quality']);
    const ALL_CATEGORIES = ["Sum", "Ag", "Ag Mgt", "Non-Ag"];
    const availableCategories = computed(() => {
      const mr = mapRegister[selectMetric.value] || {};
      return ALL_CATEGORIES.filter(c => mr[c]);
    });
    const availableAgMgt = ref([]);
    const availableWater = ref([]);
    const availableSpecies = ref([]);
    const availableLanduse = ref([]);

    const selectMetric = ref("quality");
    const selectCategory = ref("");
    const selectAgMgt = ref("");
    const selectWater = ref("");
    const selectSpecies = ref("");
    const selectLanduse = ref("");
    const selectBackend = ref("");
    const availableBackends = ref([]);
    const modelBackend = ref("");

    const METRICS_WITH_SPECIES = ['GBF3_NVIS', 'GBF4_SNES', 'GBF4_ECNES', 'GBF8_GROUP', 'GBF8_SPECIES'];
    const hasSpecies = computed(() => METRICS_WITH_SPECIES.includes(selectMetric.value));
    // GBF8 groups: the group is a level of the map tree; the item families pick it from their index.
    const treeSpecies = computed(() => hasSpecies.value && !isItems.value);
    const speciesLabel = computed(() => {
      const m = selectMetric.value;
      if (m === 'GBF3_NVIS') return 'Veg group:';
      if (m === 'GBF4_SNES' || m === 'GBF8_SPECIES') return 'Species:';
      if (m === 'GBF4_ECNES') return 'Community:';
      if (m === 'GBF8_GROUP') return 'Group:';
      return 'Species:';
    });

    const previousSelections = ref({
      "Sum": { species: "", landuse: "" },
      "Ag": { water: "", species: "", landuse: "" },
      "Ag Mgt": { agMgt: "", water: "", species: "", landuse: "" },
      "Non-Ag": { species: "", landuse: "" }
    });

    const SUM_TYPE_LABELS = { 'ALL': 'ALL', 'ag': 'Ag', 'non-ag': 'Non-Ag', 'ag-man': 'Ag Mgt' };
    function formatLanduse(val) {
      return (selectCategory.value === 'Sum') ? (SUM_TYPE_LABELS[val] || val) : val;
    }

    const dataLoaded = ref(false);
    const isLoadingData = ref(false);
    const isDrawerOpen = ref(false);

    const gbf2MaskOverlay = computed(() =>
      (dataLoaded.value && selectMetric.value === 'GBF2') ? (window.BIO_GBF2_MASK || null) : null
    );

    // Past NECMA + GBCMA vegetation works, overlaid on the MNES metrics only. The file is
    // ~1.7 MB so it is fetched the first time one of those metrics is picked, not on mount.
    const CMA_VEG_METRICS = ['GBF4_SNES', 'GBF4_ECNES'];
    const cmaVegLoaded = ref(false);
    const cmaVegOverlay = computed(() =>
      (cmaVegLoaded.value && CMA_VEG_METRICS.includes(selectMetric.value))
        ? (window.CMA_VEG_PROJECTS || null)
        : null
    );

    async function ensureCMAVegLoaded() {
      if (cmaVegLoaded.value || !CMA_VEG_METRICS.includes(selectMetric.value)) return;
      await loadScript('./data/geo/CMA_VEG.js', 'CMA_VEG_PROJECTS', VIEW_NAME);
      cmaVegLoaded.value = true;
    }

    // Overlay ids resolve against window.OverlayShp.registry; order sets stacking.
    const mapOverlays = computed(() => {
      const out = [];
      if (gbf2MaskOverlay.value) out.push({ id: 'gbf2_mask', data: gbf2MaskOverlay.value });
      if (cmaVegOverlay.value) out.push({ id: 'cma_veg', data: cmaVegOverlay.value });
      return out;
    });

    // ── Per-combo map layer loader ──────────────────────────────────────────
    const { currentLayerData, ensureComboLayer } = window.createMapLayerLoader(VIEW_NAME);
    const _safeKey = v => String(v).replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_+|_+$/g, '');   // = data_tools.safe_key

    // The shown layer {year: leaf}: an item family's from the item's map file, the others' from
    // the combo file (null while it loads).
    const currentLayer = computed(() => {
      if (!isItems.value) return currentLayerData.value;
      if (!itemMap.value) return null;
      const combo = buildCombo(selectCategory.value).map(_safeKey).join('__');
      return itemMap.value.layers?.[selectCategory.value]?.[combo] ?? {};
    });

    // Layer toggle: a second click on the selected land use hides its map layer
    const { layerOn, clickLayer, layerButtonClass, layerButtonTitle } = window.createLayerToggle(selectLanduse, [currentLayer, selectSpecies]);
    const selectMapData = computed(() => {
      const data = currentLayer.value;
      if (!data || !layerOn.value) return {};
      return data?.[selectYear.value] ?? {};
    });

    // A species can be listed but have no map layer: the report maps only layers scoring
    // above 1 ha Australia-wide. Say so rather than showing a blank map that reads as a bug.
    // `currentLayer` is null while a file loads, without flipping isLoadingData — so check
    // it too, or this flashes on every switch.
    const hasMapData = computed(() => window.MapCells.hasData(selectMapData.value));
    const showNoMapData = computed(() =>
      dataLoaded.value && !isLoadingData.value
      && currentLayer.value !== null && layerOn.value && !hasMapData.value
    );

    // For the quality metric, chart data has an extra 'backend' outermost key.
    function qualityRoot(name) {
      const isQuality = selectMetric.value === 'quality' && selectBackend.value;
      return isQuality ? window[name]?.[selectBackend.value] : window[name];
    }

    // The chart node of the shown region for a category: an item family's from the item's chart
    // file (no item level below the region); the others' from the metric's chart files, below
    // the species for GBF8 groups.
    const ITEM_CHARTS = { 'Sum': 'Sum', 'Ag': 'Ag', 'Ag Mgt': 'Am', 'Non-Ag': 'NonAg' };
    function regionNode(cat) {
      const level = selectRegionLevel.value;
      const region = selectRegion.value;
      if (isItems.value) {
        const charts = itemCharts.value;
        const chart = charts?.[ITEM_CHARTS[cat]] ?? (cat === 'Sum' ? charts?.overview_sum : undefined);
        return chart?.[level]?.[region];
      }
      const cr = chartRegister[selectMetric.value];
      const entry = cat === 'Sum' ? (cr?.['Sum'] ?? cr?.['overview']?.['sum']) : cr?.[cat];
      const node = qualityRoot(entry?.name)?.[level]?.[region];
      return hasSpecies.value ? node?.[selectSpecies.value] : node;
    }

    // The category's data below the region node: Ag by water, Ag Mgt by option then water.
    function categoryNode(cat) {
      const node = regionNode(cat);
      if (cat === 'Ag') return node?.[selectWater.value];
      if (cat === 'Ag Mgt') return node?.[selectAgMgt.value]?.[selectWater.value];
      return node;
    }

    const selectMultiInput = computed(() => {
      chartTick.value;
      if (!dataLoaded.value) return null;
      const cat = selectCategory.value;
      const landuse = selectLanduse.value;
      const candidate = categoryNode(cat);
      if (!candidate || Array.isArray(candidate) || candidate['Area'] === undefined) return null;
      if (landuse !== 'ALL' && cat !== 'Sum') {
        return {
          Percent: (candidate.Percent || []).filter(s => s.name === landuse),
          Area: (candidate.Area || []).filter(s => s.name === landuse),
        };
      }
      return candidate;
    });

    const selectMultiYAxis = {
      'Area': 'Area-weighted Score (ha)',
      'Percent': 'Relative Percentage (Pre-1750 = 100%)',
    };

    const selectChartData = computed(() => {
      chartTick.value;
      if (!dataLoaded.value) return {};
      const cat = selectCategory.value;
      const landuse = selectLanduse.value;
      const candidate = categoryNode(cat);
      let seriesData = [];
      if (cat === 'Sum') {
        const isMultiInput = candidate && !Array.isArray(candidate) && candidate['Area'] !== undefined;
        seriesData = isMultiInput ? [] : (candidate || []);
      } else if (Array.isArray(candidate)) {
        seriesData = candidate.filter(s => landuse === 'ALL' || s.name === landuse);
      }
      return {
        ...window["Chart_default_options"],
        chart: { height: 440 },
        plotOptions: { column: { stacking: 'normal' } },
        yAxis: { title: { text: availableUnit["Biodiversity"] } },
        series: seriesData,
      };
    });

    onUnmounted(() => { window.MemoryService.cleanupViewData(VIEW_NAME); });

    // ── Helpers ──────────────────────────────────────────────────────────────
    function getTree(metric, cat) {
      if (isItems.value) return itemMap.value?.tree?.[cat] ?? (cat === "Sum" || cat === "Non-Ag" ? [] : {});
      const rawTree = window[mapRegister[metric]?.[cat]?.indexName]?.tree ?? (cat === "Non-Ag" ? [] : {});
      // For quality metric the outermost tree key is backend — slice it so doCascade
      // sees the same structure as every other metric (lm → lu, am → lm → lu, etc.).
      if (metric === 'quality' && selectBackend.value && !Array.isArray(rawTree)) {
        return rawTree[selectBackend.value] ?? (cat === "Non-Ag" ? [] : {});
      }
      return rawTree;
    }

    // The index of the metric's maps: a category's combo index, or an item family's item index —
    // then the item shown (kept if the family lists it, else the first) and its files. The list is
    // the items with a map (Jinzhu, 2026-12-09).
    async function ensureIndexLoaded(metric, cat) {
      const items = mapRegister[metric]?.items;
      const entry = items ?? mapRegister[metric]?.[cat];
      if (entry?.indexName && !window[entry.indexName]) {
        isLoadingData.value = true;
        try {
          await loadScript(entry.indexPath, entry.indexName, VIEW_NAME);
        } finally {
          isLoadingData.value = false;
          indexTick.value++;
        }
      }
      if (!items) return;
      availableSpecies.value = Object.keys(window[items.indexName]?.items ?? {});
      const keep = [selectSpecies.value, previousSelections.value[cat]?.species].find(item => availableSpecies.value.includes(item));
      selectSpecies.value = keep ?? (availableSpecies.value[0] || '');
      if (selectSpecies.value) await loadItem(selectSpecies.value);
    }

    // An item's map and chart files; only the last item asked for is kept (a slow file can land
    // after the user has picked another). One load per item: a second call for an item still loading
    // (ensureIndexLoaded and the selectSpecies watcher both ask) waits on the first, which alone reads
    // the files' globals before deleting them.
    const itemLoads = new Map();                                       // key -> the load in flight
    function loadItem(item) {
      const metric = selectMetric.value;
      const key = `${metric}||${item}`;
      latestItem = key;
      if (loadedItem === key) return Promise.resolve();
      if (!itemLoads.has(key)) {
        itemLoads.set(key, readItem(metric, item, key).finally(() => itemLoads.delete(key)));
      }
      return itemLoads.get(key);
    }

    async function readItem(metric, item, key) {
      const mapEntry = mapRegister[metric].items;
      const chartEntry = chartRegister[metric].items;
      const fileName = window[mapEntry.indexName].items[item];
      const mapVar = `${mapEntry.varPrefix}__${fileName}`;
      const chartVar = `${chartEntry.varPrefix}__${fileName}`;
      isLoadingData.value = true;
      try {
        await Promise.allSettled([
          loadScript(`${mapEntry.folder}/${fileName}.js`, mapVar, VIEW_NAME),
          loadScript(`${chartEntry.folder}/${fileName}.js`, chartVar, VIEW_NAME),     // an item without a chart: no file
        ]);
      } finally {
        isLoadingData.value = false;
      }
      const map = window[mapVar] ?? null;
      const charts = window[chartVar] ?? null;
      delete window[mapVar];
      delete window[chartVar];
      if (latestItem !== key) return;
      itemMap.value = map;
      itemCharts.value = charts;
      loadedItem = key;
      chartTick.value++;
    }

    // The combo of the shown layer: [backend,] [option,] [water,] [species (GBF8 groups),] land use.
    function buildCombo(cat) {
      const b = selectMetric.value === 'quality' ? [selectBackend.value] : [];
      const sp = treeSpecies.value ? [selectSpecies.value] : [];
      if (cat === "Ag") return [...b, selectWater.value, ...sp, selectLanduse.value];
      if (cat === "Ag Mgt") return [...b, selectAgMgt.value, selectWater.value, ...sp, selectLanduse.value];
      return [...b, ...sp, selectLanduse.value];
    }

    // The combo file of the shown layer (an item family's layers are in the item's map file).
    async function _ensureLayer(cat) {
      const entry = mapRegister[selectMetric.value]?.[cat];
      if (!entry?.layerPrefix) return;
      await ensureComboLayer(entry.layerPrefix, buildCombo(cat));
    }

    // The value kept for a level: the previous one if still offered, else the first.
    const keepOrFirst = (prev, options) => (prev && options.includes(prev)) ? prev : (options[0] || '');

    // Fill the selection levels of a category from its tree, top down, keeping what was picked.
    // GBF8 groups carry the group as a tree level just above the land use; an item family's
    // item comes from its index (ensureIndexLoaded), the other metrics have none.
    async function doCascade(cat) {
      const tree = getTree(selectMetric.value, cat);
      const prev = previousSelections.value[cat] || {};
      const withSpecies = treeSpecies.value;
      if (!hasSpecies.value) {
        availableSpecies.value = [];
        selectSpecies.value = '';
      }

      // the node below the option and water levels: { species: [lu] } with GBF8 groups, else [lu]
      let node = tree;
      if (cat === "Ag Mgt") {
        availableAgMgt.value = Object.keys(tree);
        selectAgMgt.value = keepOrFirst(prev.agMgt || selectAgMgt.value, availableAgMgt.value);
        node = tree[selectAgMgt.value] || {};
      } else {
        availableAgMgt.value = [];
      }
      if (cat === "Ag" || cat === "Ag Mgt") {
        availableWater.value = Object.keys(node);
        selectWater.value = keepOrFirst(prev.water || selectWater.value, availableWater.value);
        node = node[selectWater.value] || (withSpecies ? {} : []);
      } else {
        availableWater.value = [];
      }
      if (withSpecies && !Array.isArray(node)) {
        availableSpecies.value = Object.keys(node);
        selectSpecies.value = keepOrFirst(prev.species || selectSpecies.value, availableSpecies.value);
        node = node[selectSpecies.value] || [];
      }
      availableLanduse.value = Array.isArray(node) ? node : Object.keys(node);
      selectLanduse.value = keepOrFirst(prev.landuse || selectLanduse.value, availableLanduse.value);

      await _ensureLayer(cat);
    }

    async function loadAllCharts() {
      const pending = [];
      for (const metric of availableMetrics.value) {
        for (const [key, val] of Object.entries(chartRegister[metric] || {})) {
          const entries = key === 'overview' ? Object.values(val || {}) : [val];     // `items`: per item, on pick
          for (const entry of entries) {
            if (entry?.name && !window[entry.name]) pending.push(loadScript(entry.path, entry.name, VIEW_NAME));
          }
        }
      }
      if (pending.length > 0) await Promise.allSettled(pending);
      chartTick.value++;
    }

    onMounted(async () => {
      await loadScript("./data/Supporting_info.js", "Supporting_info", VIEW_NAME);
      await loadScript("./data/chart_option/Chart_default_options.js", "Chart_default_options", VIEW_NAME);

      const runScenario = {};
      (window.Supporting_info.model_run_settings || []).forEach(s => { runScenario[s.parameter] = s.val; });

      METRIC_LABELS['GBF3_NVIS'] = 'GBF3 (NVIS)';

      // A metric is listed when its setting is on AND its writer wrote maps (Jinzhu, 2026-12-09): its map
      // index loads (an item family's: the item index, with at least one item; the others: their first
      // category's). A writer can write nothing with its setting on, e.g. WRITE_GBF3_NVIS 'selected' with
      // no group targeted: then the metric is left out rather than shown empty.
      const candidates = Object.entries(METRIC_TO_SETTING)
        .filter(([metric, settingKey]) => metric !== 'quality' && mapRegister[metric]
                                          && (settingKey === null || runScenario[settingKey] !== 'off'))
        .map(([metric]) => metric);
      const indexOf = metric => mapRegister[metric].items
        ?? ALL_CATEGORIES.map(cat => mapRegister[metric][cat]).find(entry => entry?.indexPath);
      const loaded = await Promise.allSettled(candidates.map(metric => {
        const entry = indexOf(metric);
        return window[entry.indexName] ? Promise.resolve() : loadScript(entry.indexPath, entry.indexName, VIEW_NAME);
      }));
      indexTick.value++;
      const enabledMetrics = ['quality', ...candidates.filter((metric, position) => {
        const entry = indexOf(metric);
        const wrote = loaded[position].status === 'fulfilled'
          && (!mapRegister[metric].items || Object.keys(window[entry.indexName]?.items ?? {}).length > 0);
        if (!wrote) console.warn(`Biodiversity: ${metric} is on but wrote no maps (${entry.indexPath}); not listed`);
        return wrote;
      })];
      availableMetrics.value = enabledMetrics;

      if (enabledMetrics.includes('GBF2')) {
        const mask = mapRegister['GBF2']['mask'];
        await loadScript(mask.path, mask.name, VIEW_NAME);
      }

      availableYears.value = window.Supporting_info.years;
      selectYear.value = availableYears.value[0] || 2020;

      const initMetric = enabledMetrics[0];
      const initMr = mapRegister[initMetric] || {};
      const initCat = ALL_CATEGORIES.find(c => initMr[c]) || "Ag";

      await Promise.all([ensureIndexLoaded(initMetric, initCat), loadAllCharts()]);

      selectMetric.value = initMetric;

      // Discover available backends from BIO_quality_Ag top-level keys
      if (window["BIO_quality_Ag"]) {
        const backends = Object.keys(window["BIO_quality_Ag"]);
        availableBackends.value = backends;
        const mbSetting = (window.Supporting_info.model_run_settings || []).find(s => s.parameter === "BIO_QUALITY_LAYER")?.val || "";
        modelBackend.value = mbSetting;
        selectBackend.value = backends[0] || "";
      }

      await doCascade(initCat);
      selectCategory.value = initCat;
      dataLoaded.value = true;
      ensureCMAVegLoaded();
    });

    const toggleDrawer = () => { isDrawerOpen.value = !isDrawerOpen.value; };
    watch(yearIndex, (i) => { selectYear.value = availableYears.value[i]; });
    watch(selectRegionLevel, () => { selectRegion.value = 'AUSTRALIA'; });

    watch(selectMetric, async (newMetric) => {
      ensureCMAVegLoaded();
      itemFilter.value = '';
      const mr = mapRegister[newMetric] || {};
      let cat = selectCategory.value;
      if (!mr[cat]) {
        cat = ALL_CATEGORIES.find(c => mr[c]) || cat;
        selectCategory.value = cat;      // the category watcher does the rest
        return;
      }
      await ensureIndexLoaded(newMetric, cat);
      await doCascade(cat);
    });

    // Remember a category's selection when leaving it.
    watch(selectCategory, async (newCat, oldCat) => {
      if (oldCat) {
        previousSelections.value[oldCat] = {
          agMgt: selectAgMgt.value,
          water: selectWater.value,
          species: selectSpecies.value,
          landuse: selectLanduse.value,
        };
      }
      await ensureIndexLoaded(selectMetric.value, newCat);
      await doCascade(newCat);
    });

    // A level picked by hand: remember it, then refill the levels below it.
    watch(selectAgMgt, async (newAgMgt) => {
      if (selectCategory.value !== "Ag Mgt" || !newAgMgt) return;
      previousSelections.value["Ag Mgt"].agMgt = newAgMgt;
      await doCascade("Ag Mgt");
    });

    watch(selectWater, async (newWater) => {
      const cat = selectCategory.value;
      if ((cat !== "Ag" && cat !== "Ag Mgt") || !newWater) return;
      previousSelections.value[cat].water = newWater;
      await doCascade(cat);
    });

    watch(selectSpecies, async (newSpecies) => {
      if (!hasSpecies.value || !newSpecies) return;
      const cat = selectCategory.value;
      previousSelections.value[cat].species = newSpecies;
      if (isItems.value) await loadItem(newSpecies);
      await doCascade(cat);
    });

    watch(selectLanduse, async (newLanduse) => {
      const cat = selectCategory.value;
      previousSelections.value[cat] = { ...(previousSelections.value[cat] || {}), landuse: newLanduse };
      await _ensureLayer(cat);
    });

    watch(selectBackend, async () => {
      if (selectMetric.value !== 'quality' || !selectCategory.value) return;
      await doCascade(selectCategory.value);
    });

    // The items shown in the list: those whose name holds the filter text (case ignored).
    const shownSpecies = computed(() => {
      const text = itemFilter.value.trim().toLowerCase();
      return text ? availableSpecies.value.filter(item => item.toLowerCase().includes(text)) : availableSpecies.value;
    });

    const _state = {
      layerOn, clickLayer, layerButtonClass, layerButtonTitle,
      yearIndex, selectYear, selectRegion,
      availableRegionLevels, selectRegionLevel,
      METRIC_LABELS, availableYears, availableMetrics, availableCategories,
      availableAgMgt, availableWater, availableSpecies, availableLanduse,
      selectMetric, selectCategory, selectAgMgt, selectWater, selectSpecies, selectLanduse,
      selectBackend, availableBackends, modelBackend,
      hasSpecies, speciesLabel, formatLanduse,
      selectMapData, selectChartData, selectMultiInput, selectMultiYAxis,
      gbf2MaskOverlay, cmaVegOverlay, mapOverlays, showNoMapData,
      dataLoaded, isLoadingData, isDrawerOpen, toggleDrawer,
      // Item families
      isItems, itemFilter, shownSpecies,
    };
    const _fn = v => String(v).trim().replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_+|_+$/g, '');
    _state.mapFileName = computed(() =>
      [VIEW_NAME, selectMetric.value, selectCategory.value, selectAgMgt.value, selectWater.value, selectSpecies.value, selectLanduse.value, selectYear.value]
        .filter(Boolean).map(_fn).filter(Boolean).join('__')
    );
    window._debug[VIEW_NAME] = _state;
    return _state;
  },
  template: /*html*/`
    <div class="relative w-full h-screen">

      <!-- Region level tabs + Region selection dropdown -->
      <div class="absolute w-[262px] top-28 left-[20px] z-[9999] max-w-xs">
        <!-- Drawer-style region level tabs -->
        <div class="flex gap-1 ml-2 mb-0">
          <button v-for="lvl in availableRegionLevels" :key="lvl"
            @click="selectRegionLevel = lvl"
            class="px-2 py-0.5 text-[0.65rem] font-medium rounded-t-md border border-b-0 transition-colors"
            :class="selectRegionLevel === lvl
              ? 'bg-white/90 border-gray-300 text-sky-600'
              : 'bg-white/40 border-gray-200 text-gray-500 hover:bg-white/60'">
            {{ lvl === 'region_state' ? 'State' : 'NRM' }}
          </button>
        </div>
        <!-- Dropdown panel -->
        <div class="bg-white/70 rounded-lg shadow-lg">
          <filterable-dropdown
            :key="selectRegionLevel"
            :region-type="selectRegionLevel === 'region_state' ? 'STATE' : 'NRM'">
          </filterable-dropdown>
        </div>
      </div>

      <!-- Year slider -->
      <div class="absolute top-[240px] left-[20px] z-[1001] w-[262px] bg-white/70 p-2 rounded-lg items-center">
        <p class="text-[0.8rem]">Year: <strong>{{ selectYear }}</strong></p>
        <el-slider
          v-if="availableYears && availableYears.length > 0"
          v-model="yearIndex"
          size="small"
          :min="0"
          :max="availableYears.length - 1"
          :step="1"
          :format-tooltip="index => availableYears[index]"
          :show-stops="true"
          @input="(index) => { yearIndex = index; selectYear = availableYears[index]; }"
        />
      </div>

      <!-- Data selection controls container -->
      <div class="absolute top-[325px] left-[20px] w-[320px] z-[1001] flex flex-col space-y-3 bg-white/70 p-2 rounded-lg">

        <!-- Metric buttons (always visible) -->
        <div class="flex flex-wrap gap-1 max-w-[300px]">
          <span class="text-[0.8rem] mr-1 font-medium">Metric:</span>
          <button v-for="(val, key) in availableMetrics" :key="key"
            @click="selectMetric = val"
            class="bg-white text-[#1f1f1f] text-[0.6rem] px-1 py-1 rounded mb-1"
            :class="{'bg-sky-500 text-white': selectMetric === val}">
            {{ METRIC_LABELS[val] || val }}
          </button>
        </div>

        <!-- Backend layer buttons (quality metric only) -->
        <div v-if="dataLoaded && selectMetric === 'quality' && availableBackends.length > 1" class="flex flex-wrap gap-1 max-w-[300px]">
          <span class="text-[0.8rem] mr-1 font-medium">Backend:</span>
          <button v-for="val in availableBackends" :key="val"
            @click="selectBackend = val"
            class="bg-white text-[#1f1f1f] text-[0.6rem] px-1 py-1 rounded mb-1 border border-transparent"
            :class="{
              'bg-sky-500 text-white': selectBackend === val,
              '!border-dashed !border-sky-700': val === modelBackend,
            }">
            {{ val }}
          </button>
        </div>

        <!-- Category buttons -->
        <div class="flex space-x-1">
          <span class="text-[0.8rem] mr-1 font-medium">Category:</span>
          <button v-for="(val, key) in availableCategories" :key="key"
            @click="selectCategory = val"
            class="bg-white text-[#1f1f1f] text-[0.6rem] px-1 py-1 rounded"
            :class="{'bg-sky-500 text-white': selectCategory === val}">
            {{ val }}
          </button>
        </div>

        <!-- Ag Mgt options (only for Ag Mgt category) -->
        <div v-if="dataLoaded && selectCategory === 'Ag Mgt' && availableAgMgt.length > 0" class="flex flex-wrap gap-1 max-w-[300px]">
          <span class="text-[0.8rem] mr-1 font-medium">Ag Mgt:</span>
          <button v-for="(val, key) in availableAgMgt" :key="key"
            @click="selectAgMgt = val"
            class="bg-white text-[#1f1f1f] text-[0.6rem] px-1 py-1 rounded mb-1"
            :class="{'bg-sky-500 text-white': selectAgMgt === val}">
            {{ val }}
          </button>
        </div>

        <!-- Water options (Ag and Ag Mgt only) -->
        <div v-if="selectCategory !== 'Non-Ag' && selectCategory !== 'Sum' && dataLoaded && availableWater.length > 0" class="flex flex-wrap gap-1 max-w-[300px]">
          <span class="text-[0.8rem] mr-1 font-medium">Irrigation:</span>
          <button v-for="(val, key) in availableWater" :key="key"
            @click="selectWater = val"
            class="bg-white text-[#1f1f1f] text-[0.6rem] px-1 py-1 rounded mb-1"
            :class="{'bg-sky-500 text-white': selectWater === val}">
            {{ val }}
          </button>
        </div>

        <!-- Landuse options (for Sum: shows Type dimension values) -->
        <div v-if="dataLoaded" class="flex flex-wrap gap-1 max-w-[300px]">
          <span class="text-[0.8rem] mr-1 font-medium">{{ selectCategory === 'Sum' ? 'Type:' : 'Land use:' }}</span>
          <button v-for="(val, key) in availableLanduse" :key="key"
            @click="clickLayer(val)"
            :title="layerButtonTitle(val)"
            class="bg-white text-[#1f1f1f] text-[0.6rem] px-1 py-1 rounded mb-1 border"
            :class="layerButtonClass(val)">
            {{ formatLanduse(val) }}
          </button>
        </div>

        <!-- Backend legend note -->
        <div v-if="dataLoaded && selectMetric === 'quality' && availableBackends.length > 1"
          style="font-size:0.6rem; line-height:1.3;" class="flex items-center gap-1 text-gray-500">
          <span class="inline-block px-1 py-0.5 rounded border border-dashed border-sky-700 text-[0.6rem] leading-none">abc</span>
          <span>= user-selected backend</span>
        </div>
      </div>

      <!-- Map container with slide-out chart drawer -->
      <div style="position: relative; width: 100%; height: 100%; overflow: hidden;">

        <!-- Species / VegGroup / Community panel — floating bottom-right: every item in one scrolling
             list (the item families: filtered by the text box) -->
        <div v-if="dataLoaded && availableSpecies.length > 0"
          class="absolute bottom-[20px] right-[20px] z-[1001] w-[280px] max-h-[320px] bg-white/85 rounded-lg shadow-md p-2 flex flex-col"
          :class="{ 'right-[440px]': isDrawerOpen }"
          style="transition: right 0.3s ease;">
          <div class="text-[0.8rem] font-medium mb-1 flex-shrink-0">
            {{ speciesLabel }}
            <span class="text-[0.6rem] text-gray-500 font-normal">{{ shownSpecies.length }} of {{ availableSpecies.length }}</span>
          </div>
          <input v-if="isItems"
            v-model="itemFilter"
            type="text"
            placeholder="Filter by name…"
            class="mb-1 px-1 py-0.5 text-[0.65rem] rounded border border-gray-300 flex-shrink-0" />
          <div class="flex flex-col gap-0.5 overflow-y-auto flex-1 pr-1">
            <button v-for="val in shownSpecies" :key="val"
              @click="selectSpecies = val"
              class="bg-white text-[#1f1f1f] text-[0.6rem] px-1 py-1 rounded text-left w-full"
              :class="{'bg-sky-500 text-white': selectSpecies === val}">
              {{ val }}
            </button>
          </div>
        </div>

        <!-- Loading overlay shown while lazy-loading a new map file -->
        <div v-if="isLoadingData"
          class="absolute inset-0 z-[2000] flex items-center justify-center bg-white/60 backdrop-blur-sm">
          <div class="flex flex-col items-center gap-2 text-gray-600 text-sm font-medium">
            <svg class="animate-spin h-8 w-8 text-sky-500" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
              <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
              <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8z"></path>
            </svg>
            Loading map data…
          </div>
        </div>

        <!-- Shown when the selected combination has no map layer (see hasMapData) -->
        <div v-if="showNoMapData"
          class="absolute top-1/2 left-1/2 z-[1002] -translate-x-1/2 -translate-y-1/2
                 bg-white/90 rounded-lg shadow-lg px-4 py-3 max-w-[320px] text-center pointer-events-none">
          <div class="text-[0.8rem] font-medium text-gray-700">No mapped area for this selection</div>
          <div class="text-[0.68rem] text-gray-500 mt-1 leading-snug">
            <template v-if="hasSpecies && selectSpecies">
              <strong>{{ selectSpecies }}</strong> has no cells above the mapping threshold for this
              category. Its chart values may still be non-zero — contributions outside the LUTO study
              area are scored but not mapped.
            </template>
            <template v-else>
              This combination has no cells above the mapping threshold.
            </template>
          </div>
        </div>

        <!-- Map component takes full space -->
        <regions-map
          :mapData="selectMapData"
          unit="score/ha"
          :file-name="mapFileName"
          :region-type="selectRegionLevel === 'region_state' ? 'STATE' : 'NRM'"
          :overlays="mapOverlays"
          :show-legend="!isDrawerOpen"
          style="width: 100%; height: 100%;">
        </regions-map>

        <!-- Drawer toggle button -->
        <button
          @click="toggleDrawer"
          class="absolute top-5 z-[1001] p-2.5 bg-white border border-gray-300 rounded cursor-pointer transition-all duration-300 ease-in-out"
          :class="isDrawerOpen ? 'right-[420px]' : 'right-5'">
          {{ isDrawerOpen ? '→' : '←' }}
        </button>

        <!-- Chart drawer positioned relative to map -->
        <div
          :style="{
            position: 'absolute',
            height: '50px',
            top: '10px',
            bottom: '10px',
            right: isDrawerOpen ? '0px' : '-100%',
            width: '66.666%',
            background: 'transparent',
            transition: 'right 0.3s ease',
            zIndex: 1000,
            padding: '60px 20px 20px 20px',
            boxSizing: 'border-box'
          }">
          <chart-container
            :chartData="selectChartData"
            :multiInput="selectMultiInput"
            :multiYAxis="selectMultiYAxis"
            :draggable="true"
            :zoomable="true"
            style="width: 100%; height: 200px;">
          </chart-container>
        </div>
      </div>

    </div>
  `,
};
