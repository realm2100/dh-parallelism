package com.dhparallelism.mixin;

import com.dhparallelism.generator.VirtualLodService;
import com.seibel.distanthorizons.core.dataObjects.fullData.sources.FullDataSourceV2;
import com.seibel.distanthorizons.core.file.fullDatafile.V2.FullDataSourceProviderV2;
import com.seibel.distanthorizons.core.file.fullDatafile.V2.FullDataUpdaterV2;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Ensures {@link FullDataUpdaterV2} reads raw SQLite (never pulling virtual GPU columns into
 * persistent storage) and updates the sparse SQLite overlay index + invalidates {@code VirtualLodCache}
 * whenever real chunks or player block edits are persisted to SQLite.
 */
@Mixin(value = FullDataUpdaterV2.class, remap = false)
public abstract class FullDataUpdaterV2Mixin {
    @Shadow
    @Final
    private FullDataSourceProviderV2 provider;

    @Redirect(
            method = "updateDataSource(Lcom/seibel/distanthorizons/core/dataObjects/fullData/sources/FullDataSourceV2;)V",
            at = @At(
                    value = "INVOKE",
                    target = "Lcom/seibel/distanthorizons/core/file/fullDatafile/V2/FullDataSourceProviderV2;get(J)Lcom/seibel/distanthorizons/core/dataObjects/fullData/sources/FullDataSourceV2;"
            )
    )
    private FullDataSourceV2 dhParallelism$readRawSqliteForUpdate(FullDataSourceProviderV2 targetProvider, long pos) {
        VirtualLodService.enterRawSqliteRead();
        try {
            return targetProvider.get(pos);
        } finally {
            VirtualLodService.exitRawSqliteRead();
        }
    }

    @Inject(
            method = "updateDataSource(Lcom/seibel/distanthorizons/core/dataObjects/fullData/sources/FullDataSourceV2;)V",
            at = @At(
                    value = "INVOKE",
                    target = "Lcom/seibel/distanthorizons/core/sql/repo/FullDataSourceV2Repo;save(Lcom/seibel/distanthorizons/core/sql/dto/IBaseDTO;)V",
                    shift = At.Shift.AFTER
            )
    )
    private void dhParallelism$onSqliteSaveComplete(FullDataSourceV2 inputDataSource, CallbackInfo ci) {
        VirtualLodService service = VirtualLodService.getInstance();
        if (service != null) {
            service.onSqliteDataSourceSaved(this.provider, inputDataSource);
        }
    }
}
