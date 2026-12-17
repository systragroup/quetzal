## [3.13.4] (2026-12-17)
## bug fixes
  *  read_zippedparquet: tuple columns were converted to string. restore back to tuple on read

## [3.13.3] (2026-12-17)
## Optimization
  * new to_zippedparquet and read_zippedparquet methods. (both 6x faster)
    * it's parallelize by default. will default to zippedpickle for object and dataframe columns that cannot be exported to parquet.
    * los.parquet and los.zippedpickle merge on read in a single dataframe. columns order will change in this case.
## Changes
    * road_pathfinder num_cores default to os.cpu_count() instead of 1
    * pt_pathfinder num_cores default to os.cpu_count() instead of 1

## bug fixes
    * fix a regression in parallel_call pipe method

## [3.13.2] (2026-12-15)
## Optimization
 * Faster pt pathfinder  (3x faster): 
    * Added argument fast=True to use the vertex index (int) like in analysis_pt_los.
    * this also improve analysis_pt_los performance as there is no tuple of string to arr of int conversion

## Changes 
  * preparation_analysis_pt_vertices() must be run before pathfinder or analysis_pt_los now. this ensure consistency of vertex between TransportModel and AnalysisModel
  * preparation_analysis_pt_vertices() return a new df self.pt_vertices that gives the model vertices index

## bug fixes
  * step_pt_pathfinder: add back path_analysis=True arg
  * analysis_pt_time: boarding_time was not working as a float (was using the self.links.columns)
  * AON_road_pathfinder: allow more problem in the network. let rlinks have duplicates.reindex zone_to_road when index are duplicated.
## [3.13.1] (2026-12-10)
## Changes 
 * fast pt paths analysis methods
    * rename node_index to vertex_index and index_node to index_vertex 
    * rename to_skip to omitted in analysis_pt_los()

## [3.13.0] (2026-12-10)
## Optimization
  * Faster pt paths analysis methods.
    * create _paths, _boardings etc (starting with _) as list of int. sm.index_node can be use to decode back to str.
      this new method uses less memory and is approx 5x faster. usefull when evaluating stuff on dense los.
      NOTE: not all function will support this at the moment. you can also recreate the normal paths (path of str) with self.analysis_reindex_pt_los_path(new_cols=[]). You can also provide them directly in analysis_pt_los(to_reindex=[]).
      NOTE2: nlegs are not created by this function. but they are just path[0:2] and path[-2:]
    * analysis_pt_los(fast=True) 4x faster
    * analysis_pt_time(fast=True) 2x faster
    * analysis_pt_route_type(fast=True) 2x faster

  * Logit reworked to run faster (up to 4x faster)

## bug fixes
  * incremental logit (had some edges case issues with missing od or symmetry)
  * fix bug in PT pathfinder (route_breaker with route_column other than route_id didn’t work)



## [3.12.2] (2026-11-25)

## Features
* road_pathfinder: tuple_tracker now also track od using the selected tuple. use self.merge(od=True) to return the tracked OD.
* road_pathfinder: path_tracker added to tracke every paths used at each iteration
## Changes 
* preparation_pt_nodes_on_road_nodes: renamed (typo preparation_road_nodes_on_road_nodes)
* preparation_pt_nodes_on_road_nodes: add overwrite_geom option

## [3.12.1] (2026-11-16)

## Changes

* road_pathfinder: length is optional, only compute jam_speed if present.
* step_logit: add verbose parameter
* step_logit: add a definition of infity for the mode utility 

## Bug Fix

* csa: drop_off/pickup filter was skipping foothpaths, shifting the whole process of filtering

## [3.12.0] (2026-11-07)

## Features

* road_pathfinder: LinksTracker now also track od using the select link. use self.merge(od=True) to return the tracked OD.
* preparation_car_nodes_on_road_nodes(): simpler as faster mapmatching on road_nodes only. will match pt nodes to road nodes, not on links.

## [3.11.3] (2026-10-28)

## Bug Fix

* csa: drop_off/pickup filter now filters illegal trips during a transfer
* road_pathfinder: drop geometry when converting to polars (if present).

## [3.11.2] (2026-10-23)

## Changes

* road_pathfinder: add support for .clip(0,limit) in the vdf

## Bug Fix

* road_pathfinder: add assert for duplicates index
* road_pathfinder: was failing to compute time in car_los for o==d.

## [3.11.1] (2026-10-22)

## Changes

* road_pathfinder: add limit of 2xNTLEG_PENALTY to improve performance (dont visit any access other the the first one)
* read_geojson: now parse dtypes and apply them. This fix Boolean field being read as float because of missing values.

## Bug Fix

* road_pathfinder:replace NaN with 0 in derivative. BFW was not working
* fix car_los path when its a zone to zone. add the node in between.

## [3.11.0] (2026-10-21)

## Changes

* road_pathfinder: uses target per source for increasd performances.
* road_pathfinder: ntlegs only on access (for early exit with targets)
* Update fast-dijkstra: can now provide targets per origin in the form of a csr_matrix

## [3.10.3] (2026-10-13)

## Changes

* remove targets in road_pathfinder

## [3.10.2] (2026-10-13)

## Changes

* fast_dijkstra: add back old version on all targets

## [3.10.1] (2026-10-09)

## Changes

* road_pathfinder overall slight optimization. jam_time more parallel friendly and more readable.

## [3.10.0] (2026-10-05)

## Changes

* Update fast-dijkstra: can now provide targets and a cutoff per origin
* Mapmatching : uses new fast-dijksta targets to save memory on big network. and cutoff per origin to speedup

## Bug Fix

* Mapmatching (routing distance was off)

## [3.9.5] (2026-10-01)

## Changes

* Mapmatching
  * add simplify to mapmatching on links at 100m.
  * Routing now use a dijkstra limit.
  * fix linemerge

## [3.9.4] (2026-09-30)

## Bug Fix

* Mapmatching last routing element was not ok.also a bug in the very last element that was drop

## [3.9.3] (2026-09-30)

## Changes

* Nested Logit

  * Optimize segment_paths method for large los table
  * Optimize rank_and_filter_paths method for large los table
* Disable TQDM when quetzal-transport runs on AWS

## [3.9.2] (2026-09-30)

## Changes

* MapMatching
  * for PT links: mapmatch on links geometry and not stops for better results
  * dijkstra_limit: use 2x max dist between 2 points, and do routing 3 time with max limit = 4x dijkstra limit instead of inf.
  * Optimisation for faster performance

## [3.9.1] (2026-09-28)

## Bug Fix

* new mapmatching was faulty

## [3.9.0] (2026-09-28)

## Changes

* Mapmatching
  * only return a list of matched points to road [index,road_id, offset]
  * new method to have the routing of those matched points (route_mapmatched_points()) This method work on the expanded_graph to make sure the resulting routing uses the mapmatched roads. Its also applied by trip_id once after the multi_mapmatching.
  * Use fast-dijktra and have the possibility to compute the dijkstra once for all trips (faster). This is not always an option as it required a large amount of memory on big road networks.
  * uses the link distance for the transition prob (and not acf distance between stops.)

## [3.8.7] (2026-09-16)

## Bug Fix

* Fix specific case in incremental logit when utility goes from U_ref to 0 in the project scenario.

## [3.8.6] (2026-08-21)

## Changes

* Add 'obeserved' argument to groupby_weighted average method

## [3.8.5] (2026-08-21)

## Changes

* Remove max version dependency of Jupyter Notebook

## [3.8.4] (2026-08-20)

## Features

* quenedi to_zip function can now export dict as json too.

## revert

* analysis_pt_time: remove self.links["waiting_time"].astype(float)  as its not always present in links. this should be done in the model before calling the method.

## [3.8.3] (2026-08-13)

revert building pipeline to poetry as some files are missing with uv backend

## [3.8.2] (2026-08-13)

## Features

* can read parameters as csv instead of xlsx (@LinSiyu-TL)
* add uv installation support and fixed dependencies (@bwentl)

## Changes

* road_pathfinder (normal msa one): change Lut (dict from nodes tuple to links) to a flat arr such that lut[(node_a * n_node) + node_b] = link_index. this improve memory usage for large network [#157](https://github.com/systragroup/quetzal/issues/157)
* publish to pypi with uv instead of poetry and twine (@bwentl)

## [3.8.1] (2026-08-11)

## [3.8.0] (2026-07-22)

3.8.0 tag was not on head, the correct version is 3.8.1

## Features

* Incremental Logit: It is now possible to run the logit as an incremental logit
* pickup_type and drop_off_type in CSA: Now the Connection Scan Algorithm can use the information on pickup_type and drop_off_type.

## [3.7.0] (2026-05-29 2026-06-19)

## Features

* road_pathfinder: add CompositeTracker object for having a list of trackers in the assignment.
* road_pathfinder: add TurnTracker object. only work with expanded pathfinder

## Changes

* road_pathfinder: allow zone-to-zone in the expanded graph.
* distribute_commons_on_links: can add a seceondary weight: usefull for capacitated assignment
* analysis_pt_time: add waiting_time_expr= 'headway / 2'. whith this you can specify a 'waiting_time' column.
* find_common_trips: complete rework to work on stops list and not links. results are better, but still dont catch every possible combinaisons of buses whith direction mismatch
* road_pathfinder: trackers dont get "ab_volumes" as input anymore. created in the tracker (LinkTracker) if needed. not used anymore in the road_pathfinder.

## bug fixes

* AON RoadPathfinder. uses time_columns and acces_time to do the pathfinder and the car_los time col
* distribute_commons_on_links: only put boardings on first links and alightings on last link (when there is multiple link merge together to create a common_link, not between trips)
* preparation_footpaths: if length=0: dont do any foothpaths
* create_common_links:fix bug where time was already in the common_trips. so it was not recomputed on aggregation.
* split_quenedi_rlinks: return inputed rlinks when nothing to split
* uses zone_to_road walk_time if avaible in pt_pathfinder and analysis_pt_time

## [3.6.0] (2026-05-25)

## Features

* RoadPathfinder: can now compute volumes on zone_to_road with arg: keep_connectors=True with all available methods

## Changes

* RoadPathfinder: remove ntleg penalty from args (force to 1e9) remove zone_penalty.

## bug fixes

* analysis_mode_utility: force mode_utility to be a float, route_type as pd.Category was causing issues sometime computing the mode_utility

## [3.5.1] (2026-05-07)

## bug fixes

* road_pathfinder: compute relgap with AON flow and not with the BFW flow.

## Changes

* add jupytext as dev dependencies.
* remove relgap in roadPathfinder tracker plugins as its not used and already saved in the model attributes.

## [3.5.0] (2026-05-06)

## bug fixes

* shift_loadedlinks_alighting fix append on df
* parallel_call : force the python env of the launcher for the subprocesses.

## Features

* csa: add csa_pathfinder on stops
* csa: refactor analysis_paths() to use new on_stop methods
* analysis_pt_time : added link_time_col='time' argument. so in_vehicle_time can be computed with any col

## optimization

* Logit: up to 2x faster and uses less memory using  pd.category and numpy.

## [3.4.1] (2026-04-13)

## bug fixes

* road_pathfinder: do not force index to string when using expanded_path
* road_pathfinder: accept turn_penalties on missing links without throwing an error.

## [3.4.0] (2026-04-10)

## Features

* add option to raise exception when calling parallel_call_notebook (raise_errors=True). this way, Launcher execution stop when there is an error in any period.

## Changes

* road_pathfinder: add the option to add zone_to_road in the expanded links. its not use in the wrapper as of today.
* road_pathfinder: add cost in the los too.
* refactor Parallel_call_notebook and parallel_call_python.

## optimization

* road_pathfinder: segments origin and odv compute (was computed every iteration)
* road_pathfinder: fast_assign faster. uses np.array and LUT instead of numba dict.

## bug fixes

* common_links: fix bug when common_list is empty and we want to skip. skip
* step_logit: When sorting the logit nests, we were iterating over the maximum number of children (out_degrees) instead of the mode_nests depth.
* build-system: Use Poetry as build system instead of autodiscovery.
* CSA: Force string conversion of zone_to_ransit indexes when building connections
* integrity_fix_nodeset_consistency: skip road_nodes if no road_links in the model.

## WIP

* engine.fast_utils.py
* start adding new way to compute paths and store it in LOS using numba, polars, jagged array and pyarrow.

## [3.3.0] (2026-02-04)

## Changes

* pt_pathfinder: paths_from_edges return path as tuple instead of list. usefull to drop_duplicates whithout converting to tuple (not effective on large dataframe)

## bug fixes

* read_var (excel): fix a bug when we specify a period and there is no period in the excel file
* common_trips: there was a bug in the function filling missing links making duplicates.
* common_trips: fix list extend function and expose kwargs

## [3.2.0] (2026-01-27)

## Features

* road_pathfinder : can now specify a Cost function for each segment ex: {'car': 'jam_time + length + toll', 'truck': 'jam_time + 2*toll'}

## changes

* road_pathfinder: results will be slightly different because there was some changes and bug fixes in the computation of phi (step_size):
  - base_flow was considered in the computation of relgap, not anymore.
  - relgap now is for the Cost, and not the time ( was sum(flow x time) on links, now its flow x cost on links)
  - for BFW, when finding Beta, base_flow was considered in 'flow' but not in 'auxiliary_flow'. removed in both.
  - for BFW, the derivative of jam_time around flow was used. With cost we now use sum(cost_seg * flow_seg)

## bug fixes

* common_links creation was failling for some circular lines

## [3.1.3] (2026-01-22)

## bug fixes

* pt_pathfinder: dont use column cost. recompute the cost (for boarding links)
  =>  time + headway/2 + boarding_time

## [3.1.2] (2026-01-20)

## changes

* road_pathfinder: moved default_brp and free_flow vdf from quetzal/engine/vdf.py to quetzal/engine/road_pathfinder.py
* road_pathfinder: delete the limit factory and the numba VDF function has we only support string now. (faster and simpler with polars)
* moved Api/MatrixRoadCaster Quenedi microservice to quetzal-backend/service.

## bug fixes

* road_pathfinder: Force VDF keys to be string (both vdf dict and dataframe col.) if. Mixed type in polar df is not support here. so cast all keys to string as it safer.
* os: call convertNotebook if jupyter nb convert failed
* When calling google map api for OD. set verify to True

## [3.1.1] (2026-01-15)

## changes

* add info to pypi. (github url, readme, etc)

## [3.1.0] (2026-01-15)

## changes

* add support for python 3.13
* Deploy to pypi as quetzal-transport with github action
