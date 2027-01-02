/**
 * @file   collect_independent_sets.h
 * @author Yibo Lin
 * @date   Mar 2019
 */
#ifndef _DREAMPLACE_INDEPENDENT_SET_MATCHING_COLLECT_INDEPENDENT_SETS_H
#define _DREAMPLACE_INDEPENDENT_SET_MATCHING_COLLECT_INDEPENDENT_SETS_H

#include <random>
#include "independent_set_matching/src/construct_selected_node2bin_map.h"

DREAMPLACE_BEGIN_NAMESPACE

template <typename DetailedPlaceDBType, typename IndependentSetMatchingStateType>
int partitioning_diamond(const DetailedPlaceDBType& db, IndependentSetMatchingStateType& state)
{
	// assume cells have been distributed to bins
    state.independent_sets.resize(state.batch_size);
    state.solutions.resize(state.batch_size);
    state.target_pos_x.resize(state.batch_size);
    state.target_pos_y.resize(state.batch_size);
    int num_independent_sets = 0; 
    for (int i = 0; i < db.num_movable_nodes; ++i)
    {
        int seed_node = state.ordered_nodes.at(i);
        if (state.selected_markers.at(seed_node))
        {
            typename DetailedPlaceDBType::type seed_height = db.node_size_y[seed_node];
            auto const& seed_bin = state.node2bin_map.at(seed_node);
            int num_bins_x = db.num_bins_x;
            int num_bins_y = db.num_bins_y;
            int seed_bin_x = seed_bin.bin_id/num_bins_y; 
            int seed_bin_y = seed_bin.bin_id%num_bins_y;
            auto const& bin2node_map = state.bin2node_map;
            auto& independent_set = state.independent_sets.at(num_independent_sets);
            ++num_independent_sets; 
            independent_set.clear();
            for (int j = 0; j < state.max_diamond_search_sequence; ++j)
            {
                // get bin (bx, by)
                int bx = seed_bin_x+state.search_grids.at(j).ic; 
                int by = seed_bin_y+state.search_grids.at(j).ir; 
                if (bx < 0 || bx >= num_bins_x || by < 0 || by >= num_bins_y)
                {
                    continue;
                }
                int bin_id = bx*num_bins_y + by; 
#ifdef DEBUG
                dreamplaceAssert(bin_id < (int)bin2node_map.size());
#endif
                auto const& bin2nodes = bin2node_map.at(bin_id);

                for (auto node_id : bin2nodes)
                {
#ifdef DEBUG
                    dreamplaceAssert(db.node_size_x[node_id] == db.node_size_x[seed_node]);
#endif 
                    if (db.node_size_y[node_id] == seed_height && state.selected_markers.at(node_id))
                    {
                        independent_set.push_back(node_id);
                        state.selected_markers.at(node_id) = 0; 
                        if (independent_set.size() >= (unsigned int)state.set_size)
                        {
                            break; 
                        }
                    }
                }
                if (independent_set.size() >= (unsigned int)state.set_size)
                {
                    break; 
                }
            }
            // make sure batch_size is large enough 
            if (num_independent_sets >= state.batch_size)
            {
                break; 
            }
        }
    }

#ifdef DEBUG
    std::vector<typename DetailedPlaceDBType::type> centers_x (num_independent_sets, 0); 
    std::vector<typename DetailedPlaceDBType::type> centers_y (num_independent_sets, 0); 
    std::vector<typename DetailedPlaceDBType::type> partition_distances (num_independent_sets, 0); 
	std::vector<int> partition_sizes (num_independent_sets); 
    for (int j = 0; j < num_independent_sets; ++j)
    {
        for (auto node_id : state.independent_sets.at(j))
        {
            centers_x.at(j) += db.x[node_id]; 
            centers_y.at(j) += db.y[node_id]; 
        }
        centers_x.at(j) /= state.independent_sets.at(j).size();
        centers_y.at(j) /= state.independent_sets.at(j).size();

        for (auto node_id : state.independent_sets.at(j))
        {
            partition_distances.at(j) += std::abs(db.x[node_id]-centers_x.at(j))
                + std::abs(db.y[node_id]-centers_y.at(j));
        }
    }
    for (int i = 0; i < num_independent_sets; ++i)
    {
        dreamplacePrint(kDEBUG, "partition[%d][%lu]: ", i, state.independent_sets.at(i).size());
        for (auto node_id : state.independent_sets.at(i))
        {
            dreamplacePrint(kNONE, "%d ", node_id);
        }
        if (state.independent_sets.at(i).size())
        {
            dreamplacePrint(kNONE, "; (%g, %g), avg dist %g\n", 
                    centers_x.at(i), 
                    centers_y.at(i), 
                    partition_distances.at(i)/state.independent_sets.at(i).size());
        }
        else 
        {
            dreamplacePrint(kNONE, ";\n");
        }
    }
	for (int i = 0; i < num_independent_sets; ++i)
	{
		partition_sizes.at(i) = state.independent_sets.at(i).size();
	}
	std::sort(partition_sizes.begin(), partition_sizes.end()); 
	dreamplacePrint(kDEBUG, "partition sizes: ");
	for (auto s : partition_sizes)
	{
		dreamplacePrint(kNONE, "%d ", s);
	}
	dreamplacePrint(kNONE, "\n");
#endif

    return num_independent_sets; 
}

template <typename DetailedPlaceDBType, typename IndependentSetMatchingStateType>
int collect_independent_sets(const DetailedPlaceDBType& db, IndependentSetMatchingStateType& state)
{
    construct_selected_node2bin_map(db, state);
    for (auto& independent_set : state.independent_sets)
    {
        independent_set.clear();
    }

	(void)partitioning_diamond(db, state);

    // sort sets according to large to small 
    std::sort(state.independent_sets.begin(), state.independent_sets.end(), 
            [&](const std::vector<int>& s1, const std::vector<int>& s2){
            return s1.size() > s2.size(); 
            });
    // clean small sets and count surviving sets
    int num_independent_sets = 0;
    for (int i = 0; i < (int)state.independent_sets.size(); ++i)
    {
        if (i >= state.batch_size || state.independent_sets.at(i).size() < 3U)
        {
            state.independent_sets.at(i).clear(); 
        }
        else 
        {
            num_independent_sets = i + 1; 
        }
    }
	// shrink large sets 
	for (auto& independent_set : state.independent_sets)
	{
		if (independent_set.size() > (unsigned int)state.set_size)
		{
			independent_set.resize(state.set_size);
		}
	}
    //num_independent_sets = state.independent_sets.size();
    //for (int i = 0; i < num_independent_sets; )
    //{
    //    if (state.independent_sets[i].size() < 3U)
    //    {
    //        std::swap(state.independent_sets[i], state.independent_sets[num_independent_sets-1]); 
    //        state.independent_sets[num_independent_sets-1].clear(); 
    //        --num_independent_sets; 
    //    }
    //    else 
    //    {
    //        ++i; 
    //    }
    //}

    int avg_set_size = 0; 
    int max_set_size = 0; 
    for (int i = 0; i < num_independent_sets; ++i)
    {
        avg_set_size += state.independent_sets.at(i).size();
        max_set_size = std::max(max_set_size, (int)state.independent_sets.at(i).size());
    }
    const int avg_set_sz = (num_independent_sets > 0) ? (avg_set_size / num_independent_sets) : 0;
    dreamplacePrint(kDEBUG, "%d sets, average set size %d, max set size %d\n", 
            num_independent_sets, avg_set_sz, max_set_size);

#ifdef DEBUG
    dreamplacePrint(kDEBUG, "#sizes = %lu, actual %d\n", size2id_map.size(), num_independent_sets);
    for (int i = 0; i < num_independent_sets; ++i)
    {
        auto const& independent_set = state.independent_sets.at(i);
        dreamplacePrint(kNONE, "%lu ", independent_set.size());
        typename DetailedPlaceDBType::type width = 0; 
        for (auto node_id : independent_set)
        {
            if (width == 0)
            {
                width = db.node_size_x[node_id];
            }
            else 
            {
                dreamplaceAssertMsg(width == db.node_size_x[node_id], "width inconsistent %g vs %g\n", width, db.node_size_x[node_id]);
            }
        }
    }
    dreamplacePrint(kNONE, "\n");
#endif

    return num_independent_sets; 
}

DREAMPLACE_END_NAMESPACE

#endif
